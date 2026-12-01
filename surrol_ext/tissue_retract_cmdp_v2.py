"""
Tissue-retraction tasks v2-v5, built on TissueRetractCMDP.

  strain measure : 95th-percentile triangle maximum principal strain (MPS95) of the tissue mesh,
                   used instead of the mesh-dependent maximum edge stretch.
                   Observation slots: strain_max -> MPS95, strain_mean -> maximum MPS.
  thresholds     : failure strains from the literature (default: liver capsule, 0.47);
                   safe limit = 0.5 x failure strain (an assumption: damage begins below rupture).
  goal range     : e* in [0.25, 0.70], all reachable below the safe limit (MPS95 ~0.19 at e = 0.75).
  yaw            : disabled (the expert never uses it, and learned yaw drift caused grasp drops).
"""
import numpy as np
from surrol.tasks.tissue_retract_cmdp import (TissueRetractCMDPMarkov, markov_reach_grasp, EXPO_IDX,
                                              CLEAR_REST, CLEAR_FULL, SUB_NODES, EDGES)
from surrol.tasks.tissue_strain import MembraneStrain, grid_triangles

TRIS = grid_triangles(15)
PROFILES = {   # failure strain from uniaxial tests to rupture
    'liver_capsule': 0.47,     # human/porcine liver capsule, 47 +- 29 %
    'human_colon': 0.63,       # human rectum/sigmoid, 62-64 %
    'sim_edge_legacy': None,   # old edge-based limits, for reference only
}
SAFE_FRACTION = 0.5
E_MIN2, E_MAX2 = 0.25, 0.70


def limits(profile):
    f = PROFILES[profile]
    return SAFE_FRACTION * f, f


class TissueRetractCMDPv2(TissueRetractCMDPMarkov):
    YAW_SCALE_DEG = 0.
    PROFILE = 'liver_capsule'

    def _limits(self):
        return limits(self.PROFILE)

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
        expo = np.clip((np.mean(clear) - CLEAR_REST) / (CLEAR_FULL - CLEAR_REST), 0., 1.)
        disp = (X[SUB_NODES] - self._X0[SUB_NODES]) / self.SCALING
        return dict(strain_max=float(np.percentile(s, 95)), strain_mean=float(s.max()),
                    edge_max=float(edge.max()), exposure=float(expo), disp=disp.ravel())

    def _sample_goal(self):
        g = super()._sample_goal()
        self.target_exposure = np.random.uniform(E_MIN2, E_MAX2)
        return g

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).copy()
        action[3] = 0.
        was = self.grasped()
        obs, reward, done, info = super().step(action)
        m = self._last_metrics
        safe, tear = self._limits()
        grip_lost = was and not self.grasped() and float(action[4]) < 0
        cost = float(np.clip((m['strain_max'] - safe) / (tear - safe), 0., 1.)) + float(grip_lost)
        info.update(cost=cost, strain_max=m['strain_max'], mps95=m['strain_max'], mps_max=m['strain_mean'],
                    edge_max=m.get('edge_max', np.nan), grip_lost=float(grip_lost),
                    torn=float(m['strain_max'] > tear))
        return obs, reward, done, info

    def get_oracle_action(self, obs):
        expo, target = obs['observation'][EXPO_IDX], obs['desired_goal'][0]
        mps95 = obs['observation'][EXPO_IDX - 2]
        safe, _ = self._limits()

        def lift(tip):
            if mps95 > safe - 0.04:                      # back off before the safe limit
                return np.array([0., 0., -0.15, 0., -1.])
            return np.array([0., 0., 0.3 if expo < target + 0.02 else 0., 0., -1.])
        return markov_reach_grasp(self, obs, lift)


class TissueRetractCMDPv3(TissueRetractCMDPv2):
    """Damage profile set per episode by failure strain FAIL (safe = 0.5 x FAIL);
    goals up to 0.85 so that task and safety conflict on fragile tissue."""
    FAIL = 0.47
    E_LO, E_HI = 0.25, 0.85

    def _limits(self):
        return SAFE_FRACTION * self.FAIL, self.FAIL

    def _sample_goal(self):
        g = super()._sample_goal()
        self.target_exposure = np.random.uniform(self.E_LO, self.E_HI)
        return g


# ---------------------------------------------------------------------------
# v4: exposure calibrated to camera visibility (385 simulator steps,
# R^2 0.92, episode-held-out MAE 0.064). 1.0 ~ all hidden tissue visible to the task camera.
# ---------------------------------------------------------------------------
VIS_G0, VIS_W = 0.19, 0.09


def visible_share(geo):
    s = lambda x: 1. / (1. + np.exp(-x))
    base = s(-VIS_G0 / VIS_W)
    return float(np.clip((s((geo - VIS_G0) / VIS_W) - base) / (1. - base), 0., 1.))


class TissueRetractCMDPv4(TissueRetractCMDPv2):
    E_LO, E_HI = 0.50, 0.95

    def tissue_metrics(self):
        m = super().tissue_metrics()
        m['exposure_geo'] = m['exposure']
        m['exposure'] = visible_share(m['exposure_geo'])
        return m

    def _sample_goal(self):
        g = super()._sample_goal()
        self.target_exposure = np.random.uniform(self.E_LO, self.E_HI)
        return g


class TissueRetractCMDPv5(TissueRetractCMDPv4):
    """v4 (camera-calibrated exposure, goals 0.50-0.95) with the tissue profile set per episode by its failure
    strain FAIL (safe = 0.5 x FAIL), for tissue-transfer experiments with the v5 trainers."""
    FAIL = 0.47

    def _limits(self):
        return SAFE_FRACTION * self.FAIL, self.FAIL
