"""TissueRetractExposure: goal-conditioned, safety-constrained tissue retraction (the original task).

Differences from TissueRetract_v0 (the base paper's MDP):
  goal    : [target exposure, 1.0 (grasped)] instead of a 3D point
  state   : adds tissue strain, 16 sub-sampled node displacements, grasp-constraint force (tension proxy),
            grasp flag, exposure, anchor velocity and the previous action
  action  : jaw is a continuous angle command; yaw is disabled (learned yaw drift caused grasp drops)
  reward  : sparse, 0 if the target is reached while grasped, else -1 (HER compatible)
  limits  : each episode's tissue has a failure strain FAIL; safe limit = 0.5 x FAIL (an assumption:
            damage begins below rupture). info['cost'] = graded violation + 1 per grip loss
  strain  : 95th-percentile triangle maximum principal strain (MPS95) of the tissue mesh
  exposure: geometric clearance of the hidden tissue, calibrated to camera visibility
            (385 simulator steps, R^2 0.92, held-out MAE 0.064); 1.0 ~ all hidden tissue visible

Scripted lifts give clearance 0.095 -> peak strain 0.14, 0.131 -> 0.25, 0.165 -> 0.42; the grip is lost above ~0.43.
"""
import numpy as np
import pybullet as p

from surrol.tasks.tissue_retract import TissueRetract
from surrol.tasks.tissue_strain import MembraneStrain, grid_triangles
from surrol.utils.pybullet_utils import get_link_pose, wrap_angle
from surrol.utils.robotics import get_euler_from_matrix, get_matrix_from_euler

N_GRID = 15
_idx = np.arange(N_GRID * N_GRID).reshape(N_GRID, N_GRID)
EDGES = np.concatenate([
    np.stack([_idx[:, :-1].ravel(), _idx[:, 1:].ravel()], 1),
    np.stack([_idx[:-1].ravel(), _idx[1:].ravel()], 1)])
SUB_NODES = _idx[1::4, 1::4].ravel()          # 4 x 4 = 16 nodes
TRIS = grid_triangles(N_GRID)

SAFE_FRACTION = 0.5
CLEAR_REST, CLEAR_FULL = 0.045, 0.165         # cloth clearance above hidden tissue -> geometric clearance 0..1
VIS_G0, VIS_W = 0.19, 0.09                    # clearance -> camera visibility
EXPO_IDX = 22   # robot 7, anchor 3, rel 3, vel 3, grasp 1, force 3, strain_p95, strain_max, exposure
HOVER_H, GRASP_H = (-0.0007 + 0.0102 + 0.005), (-0.0007 + 0.0102)


def visible_share(clearance):
    s = lambda x: 1. / (1. + np.exp(-x))
    base = s(-VIS_G0 / VIS_W)
    return float(np.clip((s((clearance - VIS_G0) / VIS_W) - base) / (1. - base), 0., 1.))


def reach_and_grasp(env, obs, lift_fn):
    """Scripted approach -> descend -> grasp, then lift_fn(tip). The phase is read from the observation
    (jaw angle, tip-anchor offset), so the expert can be imitated from observations."""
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


class TissueRetractExposure(TissueRetract):
    ACTION_MODE = 'yaw'
    E_LO, E_HI = 0.50, 0.95        # range of exposure targets
    E_TOL = 0.0
    FAIL = 0.47                    # failure strain of the current tissue

    def _limits(self):
        return SAFE_FRACTION * self.FAIL, self.FAIL

    # ---------- scene ----------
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
        self._yaw0 = None

    def _nodes(self):
        return np.array(p.getMeshData(self.cloth_id, -1, flags=p.MESH_DATA_SIMULATION_MESH)[1])

    def tissue_metrics(self):
        X = self._nodes()
        if self._X0 is None:
            self._X0 = X.copy()
            self._L0 = np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1)
            self._ms = MembraneStrain(self._X0, TRIS)
        s = self._ms.principal(X)
        edge = np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1) / self._L0 - 1.
        clear = []
        for h in self.hidden_pos:
            k = np.argsort(np.linalg.norm(X[:, :2] - h[:2], axis=1))[:4]
            clear.append(X[k, 2].mean() - h[2])
        clearance = float(np.clip((np.mean(clear) - CLEAR_REST) / (CLEAR_FULL - CLEAR_REST), 0., 1.))
        disp = (X[SUB_NODES] - self._X0[SUB_NODES]) / self.SCALING
        return dict(strain_p95=float(np.percentile(s, 95)), strain_max=float(s.max()), edge_max=float(edge.max()),
                    exposure=visible_share(clearance), clearance=clearance, disp=disp.ravel())

    def grasped(self):
        return self._contact_constraint is not None

    def grasp_force(self):
        if self._contact_constraint is None:
            return np.zeros(3)
        return np.array(p.getConstraintState(self._contact_constraint)[:3]) / 20.

    # ---------- goal ----------
    def _sample_goal(self):
        np.random.uniform(size=2)      # two unused draws that keep the random stream of the reported runs
        self.target_exposure = np.random.uniform(self.E_LO, self.E_HI)
        # internal 3D point, only used for the goal marker and the base class waypoints
        return np.array([self.mesh_location[0] + 0.22, self.mesh_location[1], self.mesh_location[2] + 0.08])

    def reset(self):
        super().reset()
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
            m = dict(strain_p95=0., strain_max=0., exposure=0., disp=np.zeros(48))
        else:
            m = self.tissue_metrics()
        vel = (anchor - self._prev_anchor) / self.SCALING if self._prev_anchor is not None else np.zeros(3)
        self._last_metrics = m
        observation = np.concatenate([
            robot, anchor, anchor - robot[:3], vel * 10.,
            [float(self.grasped())], self.grasp_force(),
            [m['strain_p95'], m['strain_max'], m['exposure']], m['disp'] * 10.,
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
        yaw = wrap_angle(rot[2])                                   # held near the initial yaw
        yaw = self._yaw0 + np.clip(wrap_angle(yaw - self._yaw0), -np.pi / 2, np.pi / 2)
        pose_world[:3, :3] = get_matrix_from_euler((self.psm1_eul[0], self.psm1_eul[1], yaw))
        self.psm1.move(self.psm1.pose_world2rcm(pose_world))
        self.psm1.move_jaw(np.deg2rad(jaw_deg))
        if jaw_deg < 20.:
            self._activate(0)
        else:
            self._release(0)

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).copy()
        action[3] = 0.
        self._prev_anchor = np.array(get_link_pose(self.obj_id, -1)[0])
        was = self.grasped()
        obs, reward, done, info = super().step(action)
        self._prev_action = np.clip(action, -1, 1)
        obs = self._get_obs()
        m = self._last_metrics
        safe, tear = self._limits()
        grip_lost = was and not self.grasped() and float(action[4]) < 0
        cost = float(np.clip((m['strain_p95'] - safe) / (tear - safe), 0., 1.)) + float(grip_lost)
        info.update(is_success=self._is_success(obs['achieved_goal'], obs['desired_goal']),
                    cost=cost, strain_max=m['strain_p95'], mps95=m['strain_p95'], mps_max=m['strain_max'],
                    edge_max=m.get('edge_max', np.nan), exposure=m['exposure'],
                    grip_lost=float(grip_lost), torn=float(m['strain_p95'] > tear))
        reward = self.compute_reward(obs['achieved_goal'], obs['desired_goal'], info)
        return obs, reward, done, info

    # ---------- reward / success (vectorised for HER) ----------
    def _is_success(self, achieved_goal, desired_goal):
        ag, dg = np.asarray(achieved_goal), np.asarray(desired_goal)
        return ((ag[..., 0] >= dg[..., 0] - self.E_TOL) & (ag[..., 1] >= 0.5)).astype(np.float32)

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self._is_success(achieved_goal, desired_goal) - 1.

    # ---------- scripted expert ----------
    def get_oracle_action(self, obs):
        expo, target = obs['observation'][EXPO_IDX], obs['desired_goal'][0]
        strain = obs['observation'][EXPO_IDX - 2]
        safe, _ = self._limits()

        def lift(tip):
            if strain > safe - 0.04:                     # back off before the safe limit
                return np.array([0., 0., -0.15, 0., -1.])
            return np.array([0., 0., 0.3 if expo < target + 0.02 else 0., 0., -1.])
        return reach_and_grasp(self, obs, lift)
