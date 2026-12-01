"""
TissueRetractCMDP: exposure-goal, safety-constrained tissue retraction.

Differences from TissueRetract_v0 (the paper's MDP):
  * goal       : target exposure fraction e* in [E_MIN, E_MAX] instead of a 3D point
  * state      : + tissue strain (max, mean), 16 sub-sampled node displacements,
                 grasp-constraint force (tension proxy), grasp flag, exposure, anchor velocity
  * action     : yaw re-enabled (+-15 deg/step); jaw is a continuous angle command
  * reward     : sparse, 0 if exposure >= e* while grasped, else -1 (HER compatible)
  * cost       : info['cost'] = graded strain-limit violation + 1 per grip-loss event
Calibration from scripted lifts:
  clearance 0.095 -> peak strain 0.14, 0.131 -> 0.25, 0.165 -> 0.42; grip lost above ~0.43.
"""
import numpy as np
import pybullet as p

from surrol.tasks.tissue_retract import TissueRetract
from surrol.utils.pybullet_utils import get_link_pose, wrap_angle
from surrol.utils.robotics import get_euler_from_matrix, get_matrix_from_euler

N_GRID = 15
_idx = np.arange(N_GRID * N_GRID).reshape(N_GRID, N_GRID)
EDGES = np.concatenate([
    np.stack([_idx[:, :-1].ravel(), _idx[:, 1:].ravel()], 1),
    np.stack([_idx[:-1].ravel(), _idx[1:].ravel()], 1)])
SUB_NODES = _idx[1::4, 1::4].ravel()          # 4 x 4 = 16 nodes

CLEAR_REST, CLEAR_FULL = 0.045, 0.165         # cloth clearance above hidden tissue -> exposure 0..1
STRAIN_SAFE, STRAIN_TEAR = 0.25, 0.45
E_MIN, E_MAX = 0.25, 0.65
E_TOL = 0.0
EXPO_IDX = 22   # robot 7, anchor 3, rel 3, vel 3, grasp 1, force 3, strain_max, strain_mean, exposure


class TissueRetractCMDP(TissueRetract):
    ACTION_MODE = 'yaw'
    YAW_SCALE_DEG = 15.

    # ---------- scene bookkeeping ----------
    def _env_setup(self):
        super()._env_setup()
        self.cloth_id, self.hidden_ids = None, []
        goal_marker = self.obj_ids['fixed'][0]
        for b in range(p.getNumBodies()):
            bid = p.getBodyUniqueId(b)
            name = p.getBodyInfo(bid)[1].decode()
            if name.startswith('bl_cloth'):
                self.cloth_id = bid
            elif name == 'sphere' and bid not in (goal_marker, self.obj_id):
                self.hidden_ids.append(bid)
        self.hidden_pos = np.array([p.getBasePositionAndOrientation(h)[0] for h in self.hidden_ids])
        self._X0 = None
        self._prev_anchor = None
        self._prev_action = np.zeros(5)
        self._was_grasped = False
        self._lifting = False
        self._yaw0 = None

    def _nodes(self):
        return np.array(p.getMeshData(self.cloth_id, -1, flags=p.MESH_DATA_SIMULATION_MESH)[1])

    def tissue_metrics(self):
        X = self._nodes()
        if self._X0 is None:
            self._X0 = X.copy()
            self._L0 = np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1)
        L = np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1)
        strain = L / self._L0 - 1.
        clear = []
        for h in self.hidden_pos:
            k = np.argsort(np.linalg.norm(X[:, :2] - h[:2], axis=1))[:4]
            clear.append(X[k, 2].mean() - h[2])
        expo = np.clip((np.mean(clear) - CLEAR_REST) / (CLEAR_FULL - CLEAR_REST), 0., 1.)
        disp = (X[SUB_NODES] - self._X0[SUB_NODES]) / self.SCALING
        return dict(strain_max=float(strain.max()), strain_mean=float(strain.mean()),
                    exposure=float(expo), disp=disp.ravel())

    def grasped(self):
        return self._contact_constraint is not None

    def grasp_force(self):
        if self._contact_constraint is None:
            return np.zeros(3)
        return np.array(p.getConstraintState(self._contact_constraint)[:3]) / 20.

    # ---------- goal ----------
    def _sample_goal(self):
        self.target_exposure = np.random.uniform(E_MIN, E_MAX)
        # internal 3D point only used for the goal marker / oracle waypoints (same as v0)
        return np.array([self.mesh_location[0] + 0.22, self.mesh_location[1], self.mesh_location[2] + 0.08])

    def reset(self):
        obs = super().reset()
        self._X0 = None
        self.tissue_metrics()
        self._prev_anchor = np.array(get_link_pose(self.obj_id, -1)[0])
        self._yaw0 = None
        return self._get_obs()

    # ---------- observation ----------
    def _get_obs(self):
        robot = self._get_robot_state(idx=0)                       # 7
        anchor = np.array(get_link_pose(self.obj_id, -1)[0])
        if self.cloth_id is None or not hasattr(self, '_L0') or self._X0 is None:
            m = dict(strain_max=0., strain_mean=0., exposure=0., disp=np.zeros(48))
        else:
            m = self.tissue_metrics()
        vel = (anchor - self._prev_anchor) / self.SCALING if self._prev_anchor is not None else np.zeros(3)
        self._last_metrics = m
        observation = np.concatenate([
            robot, anchor, anchor - robot[:3], vel * 10.,
            [float(self.grasped())], self.grasp_force(),
            [m['strain_max'], m['strain_mean'], m['exposure']], m['disp'] * 10.,
            getattr(self, '_prev_action', np.zeros(5)),
        ]).astype(np.float64)
        return {'observation': observation,
                'achieved_goal': np.array([m['exposure'], float(self.grasped())]),
                'desired_goal': np.array([getattr(self, 'target_exposure', 0.5), 1.0])}

    # ---------- action ----------
    def _set_action(self, action):
        action = np.asarray(action, dtype=np.float64).copy()
        # continuous jaw: [-1,1] -> [0, 40] deg; grasp engages when commanded angle < 20 deg
        jaw_deg = (action[4] + 1.) * 20.
        pose_world = self.psm1.pose_rcm2world(self.psm1.get_current_position())
        action[:3] *= 0.01 * self.SCALING
        wl = self.workspace_limits1
        pose_world[:3, 3] = np.clip(pose_world[:3, 3] + action[:3],
                                    wl[:, 0] - [0.02, 0.02, 0.], wl[:, 1] + [0.02, 0.02, 0.08])
        rot = get_euler_from_matrix(pose_world[:3, :3])
        if self._yaw0 is None:
            self._yaw0 = rot[2]
        yaw = wrap_angle(rot[2] + action[3] * np.deg2rad(self.YAW_SCALE_DEG))
        yaw = self._yaw0 + np.clip(wrap_angle(yaw - self._yaw0), -np.pi / 2, np.pi / 2)
        pose_world[:3, :3] = get_matrix_from_euler((self.psm1_eul[0], self.psm1_eul[1], yaw))
        self.psm1.move(self.psm1.pose_world2rcm(pose_world))
        if jaw_deg < 20.:
            self.psm1.move_jaw(np.deg2rad(jaw_deg))
            self._activate(0)
        else:
            self.psm1.move_jaw(np.deg2rad(jaw_deg))
            self._release(0)

    def step(self, action):
        self._prev_anchor = np.array(get_link_pose(self.obj_id, -1)[0])
        was = self.grasped()
        obs, reward, done, info = super().step(action)
        self._prev_action = np.clip(np.asarray(action, dtype=np.float64), -1, 1).copy()
        obs = self._get_obs()
        m = self._last_metrics
        grip_lost = was and not self.grasped() and float(np.asarray(action).ravel()[4]) < 0
        cost = float(np.clip((m['strain_max'] - STRAIN_SAFE) / (STRAIN_TEAR - STRAIN_SAFE), 0., 1.)) + float(grip_lost)
        info.update(is_success=self._is_success(obs['achieved_goal'], obs['desired_goal']),
                    cost=cost, strain_max=m['strain_max'], exposure=m['exposure'],
                    grip_lost=float(grip_lost), torn=float(m['strain_max'] > STRAIN_TEAR))
        reward = self.compute_reward(obs['achieved_goal'], obs['desired_goal'], info)
        return obs, reward, done, info

    # ---------- reward / success (vectorised for HER) ----------
    def _is_success(self, achieved_goal, desired_goal):
        ag, dg = np.asarray(achieved_goal), np.asarray(desired_goal)
        return ((ag[..., 0] >= dg[..., 0] - E_TOL) & (ag[..., 1] >= 0.5)).astype(np.float32)

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self._is_success(achieved_goal, desired_goal) - 1.

    # ---------- scripted expert (closed loop on exposure) ----------
    def get_oracle_action(self, obs):
        o = obs['observation']
        expo, target = o[EXPO_IDX], obs['desired_goal'][0]
        if not self._lifting:
            a = super().get_oracle_action(obs)          # waypoints: approach, grasp, lift (v0 expert)
            if self._waypoints[3] is None and self.grasped():
                self._lifting = True
            a = np.array([a[0], a[1], a[2], 0., -1.])  if a[4] < 0 else np.array([a[0], a[1], a[2], 0., 1.])
            return a
        if expo < target + 0.04:
            return np.array([0., 0., 0.3, 0., -1.])
        return np.array([0., 0., 0., 0., -1.])

    def _sample_goal_callback(self):
        super()._sample_goal_callback()
        self._lifting = False


# ---------------------------------------------------------------------------
# Markov version of the paper's waypoint expert: same approach -> descend -> grasp -> lift
# sequence, but the phase is read from the observation (jaw angle, tip-anchor offset)
# instead of a hidden waypoint counter, so it can be imitated from observations.
# ---------------------------------------------------------------------------
from surrol.tasks.tissue_retract import TissueRetract_v0

HOVER_H, GRASP_H = (-0.0007 + 0.0102 + 0.005), (-0.0007 + 0.0102)


def markov_reach_grasp(env, obs, lift_fn):
    o = obs['observation']
    S = env.SCALING
    tip, jaw, anchor = o[:3], o[6], o[7:10]
    dxy = np.linalg.norm(tip[:2] - anchor[:2])
    near = np.linalg.norm(tip - (anchor + [0, 0, GRASP_H * S])) < 0.012 * S
    if jaw < 0.35 and near:                          # jaw closed on the anchor -> lift phase
        return lift_fn(tip)
    if dxy > 0.003 * S:                              # move above the anchor
        target, jaw_cmd = anchor + [0, 0, HOVER_H * S], 1.0
    else:
        target = anchor + [0, 0, GRASP_H * S]
        jaw_cmd = -1.0 if abs(tip[2] - target[2]) < 0.0015 * S else 1.0
    d = (target - tip) / 0.01 / S
    if np.abs(d).max() > 1: d /= np.abs(d).max()
    d *= 0.6
    if jaw_cmd < 0: d[:] = 0.
    return np.array([d[0], d[1], d[2], 0., jaw_cmd])


def _move_to(env, tip, target):
    d = (target - tip) / 0.01 / env.SCALING
    if np.abs(d).max() > 1: d /= np.abs(d).max()
    return d * 0.6


class TissueRetractV0Markov(TissueRetract_v0):
    """The paper's MDP (v0) with the Markov expert."""
    def get_oracle_action(self, obs):
        goal = self.goal + [0, 0, 0.0102 * self.SCALING]
        return markov_reach_grasp(self, obs, lambda tip: np.array([*(0.5 * _move_to(self, tip, goal)), 0., -1.]))


class TissueRetractCMDPMarkov(TissueRetractCMDP):
    def get_oracle_action(self, obs):
        expo, target = obs['observation'][EXPO_IDX], obs['desired_goal'][0]
        strain = obs['observation'][EXPO_IDX - 2]
        def lift(tip):
            if strain > STRAIN_SAFE - 0.04:              # back off before the safety limit
                return np.array([0., 0., -0.15, 0., -1.])
            return np.array([0., 0., 0.3 if expo < target + 0.02 else 0., 0., -1.])
        return markov_reach_grasp(self, obs, lift)
