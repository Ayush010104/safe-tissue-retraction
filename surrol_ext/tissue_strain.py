"""
Continuum strain measures for the cloth (membrane) mesh.

max_principal_strain: for every triangle, the in-plane deformation gradient F (3x2) is built
from rest and current edge vectors; the right Cauchy-Green tensor C = F^T F gives principal
stretches lambda_i = sqrt(eig(C)). Engineering principal strain = lambda_max - 1, the
quantity tensile tests report as "strain at failure", and the basis of the maximum
principal strain (MPS) injury criterion used in tissue biomechanics.
Each quad is split along both diagonals (4 triangles) so the result does not depend on
the triangulation direction.
"""
import numpy as np


def grid_triangles(n):
    idx = np.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    d, c = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1),
                           np.stack([a, b, d], 1), np.stack([b, c, d], 1)])


def grid_edges(n):
    idx = np.arange(n * n).reshape(n, n)
    return np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                           np.stack([idx[:-1].ravel(), idx[1:].ravel()], 1)])


class MembraneStrain:
    def __init__(self, X0, tris):
        self.tris = tris
        e1 = X0[tris[:, 1]] - X0[tris[:, 0]]
        e2 = X0[tris[:, 2]] - X0[tris[:, 0]]
        u = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        nrm = np.cross(e1, e2); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        v = np.cross(nrm, u)
        Dm = np.stack([np.stack([(e1 * u).sum(1), (e2 * u).sum(1)], 1),
                       np.stack([(e1 * v).sum(1), (e2 * v).sum(1)], 1)], 1)   # (T,2,2)
        self.Dm_inv = np.linalg.inv(Dm)

    def principal(self, X):
        t = self.tris
        D = np.stack([X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]], 2)  # (T,3,2)
        F = D @ self.Dm_inv
        C = np.transpose(F, (0, 2, 1)) @ F
        tr, det = C[:, 0, 0] + C[:, 1, 1], np.linalg.det(C)
        disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0.))
        lam_max = np.sqrt(np.maximum(tr / 2 + disc, 0.))
        return lam_max - 1.                                                  # (T,)
