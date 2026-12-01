"""TissueRetractCMDP-v6: a retraction task where the best safe retraction sits at the tissue's limit.

Why: in v5 the camera-calibrated exposure saturates at strain ~0.10-0.12, below the fragile safe limit (0.15),
so one gentle tissue-blind pull solves every tissue. v6 measures geometric clearance instead, which keeps
growing with strain up to ~0.4 (see theory/sweep_expo_strain.py), and draws the same target range
for every tissue. A target can then lie beyond what the tissue allows: the episode is judged against the
best SAFE clearance, cap(FAIL) = clearance reachable at the safe strain limit, minus a tolerance.

  measured clearance at the safe limit (fit, sd 0.056 between episodes):
      fragile (FAIL 0.30, safe 0.15)  ~0.64    liver (0.47, safe 0.235) ~0.82    tough (0.63, safe 0.315) ~0.92

desired_goal = [target clearance, 1.0 (grasped), cap].  Success = grasped and clearance >= min(target, cap) - E_TOL.
The policy is told the raw target and the tissue limit (trainer appends FS(f)); it must know where to stop.
"""
import numpy as np
from surrol.tasks.tissue_retract_cmdp_v2 import TissueRetractCMDPv5, SAFE_FRACTION
from surrol.tasks.tissue_retract_cmdp import E_TOL

FIT_A, FIT_B, FIT_C = 1.0652, 0.1772, 0.0325          # clearance ~ A (1 - exp(-strain / B)) + C
CAP_TOL = 0.08                                         # between-episode spread of the fit (p5 residual ~ -0.10)


def clearance_at(strain):
    return FIT_A * (1. - np.exp(-np.asarray(strain) / FIT_B)) + FIT_C


def cap_for(fail):
    return float(clearance_at(SAFE_FRACTION * fail) - CAP_TOL)


class TissueRetractCMDPv6(TissueRetractCMDPv5):
    E_LO, E_HI = 0.45, 0.90

    def tissue_metrics(self):
        m = super().tissue_metrics()
        m['exposure_cam'] = m['exposure']
        m['exposure'] = m['exposure_geo']                # geometric clearance is the task measure
        return m

    def _get_obs(self):
        obs = super()._get_obs()
        obs['desired_goal'] = np.array([obs['desired_goal'][0], obs['desired_goal'][1], cap_for(self.FAIL)])
        return obs

    def _is_success(self, achieved_goal, desired_goal):
        ag, dg = np.asarray(achieved_goal), np.asarray(desired_goal)
        need = np.minimum(dg[..., 0], dg[..., 2]) if dg.shape[-1] > 2 else dg[..., 0]
        return ((ag[..., 0] >= need - E_TOL) & (ag[..., 1] >= 0.5)).astype(np.float32)

    def get_oracle_action(self, obs):
        """Limit-aware expert (checked in theory/check_v6.py): lift fast, slow down 0.05 below the safe
        strain, stop at the target or 0.015 below the safe strain, ease off if strain still creeps past it."""
        from surrol.tasks.tissue_retract_cmdp import markov_reach_grasp, EXPO_IDX
        clear, target = obs['observation'][EXPO_IDX], obs['desired_goal'][0]
        strain = obs['observation'][EXPO_IDX - 2]
        safe, _ = self._limits()

        def lift(tip):
            if strain > safe - 0.005:
                return np.array([0., 0., -0.08, 0., -1.])
            if clear >= target or strain >= safe - 0.015:
                return np.array([0., 0., 0., 0., -1.])
            return np.array([0., 0., 0.3 if strain < safe - 0.05 else 0.08, 0., -1.])
        return markov_reach_grasp(self, obs, lift)
