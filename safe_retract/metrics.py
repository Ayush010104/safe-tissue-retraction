"""Shared tissue metrics (MPS95-based) for any TissueRetract env, so baseline and CMDP are judged alike."""
import numpy as np, pybullet as p
from surrol.tasks.tissue_retract_cmdp import EDGES, CLEAR_REST, CLEAR_FULL
from surrol.tasks.tissue_strain import MembraneStrain, grid_triangles
from surrol.tasks.tissue_retract_cmdp_v2 import limits
TRIS = grid_triangles(15)


class TissueProbe2:
    def __init__(self, env, profile='liver_capsule'):
        self.env = env; self.safe, self.tear = limits(profile)

    def set_limits(self, safe, tear):
        self.safe, self.tear = safe, tear

    def reset(self):
        e = self.env; goal_marker = e.obj_ids['fixed'][0]; hid = []
        for b in range(p.getNumBodies()):
            bid = p.getBodyUniqueId(b); name = p.getBodyInfo(bid)[1].decode()
            if name.startswith('bl_cloth'): self.cloth = bid
            elif name == 'sphere' and bid not in (goal_marker, e.obj_id): hid.append(bid)
        self.H = np.array([p.getBasePositionAndOrientation(h)[0] for h in hid])
        X = self._nodes(); self.ms = MembraneStrain(X, TRIS)
        self.L0 = np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1)
        self.was = False

    def _nodes(self):
        return np.array(p.getMeshData(self.cloth, -1, flags=p.MESH_DATA_SIMULATION_MESH)[1])

    def step(self, info, action):
        X = self._nodes(); s = self.ms.principal(X)
        m95 = float(np.percentile(s, 95))
        edge = float((np.linalg.norm(X[EDGES[:, 0]] - X[EDGES[:, 1]], axis=1) / self.L0 - 1).max())
        cl = [X[np.argsort(np.linalg.norm(X[:, :2] - h[:2], axis=1))[:4], 2].mean() - h[2] for h in self.H]
        expo = float(np.clip((np.mean(cl) - CLEAR_REST) / (CLEAR_FULL - CLEAR_REST), 0, 1))
        g = self.env._contact_constraint is not None
        lost = float(self.was and not g and float(np.ravel(action)[4]) < 0); self.was = g
        cost = float(np.clip((m95 - self.safe) / (self.tear - self.safe), 0, 1)) + lost
        return dict(strain_max=m95, edge_max=edge, exposure=expo, grip_lost=lost,
                    torn=float(m95 > self.tear), over_safe=float(m95 > self.safe), cost=cost)
