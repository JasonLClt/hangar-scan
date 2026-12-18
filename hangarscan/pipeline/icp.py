"""Point-to-plane ICP with a robust (Huber) weight and a pose prior.

Used twice: (1) robot localisation, lidar scan vs. the hangar map plus the
object map built so far, and (2) scanner-frame registration against the
dense model built from earlier frames.
"""
import numpy as np
from scipy.spatial import cKDTree

from ..geom import rotvec_to_R


def estimate_normals(pts, k=12, tree=None):
    tree = tree or cKDTree(pts, balanced_tree=False, compact_nodes=False)
    _, idx = tree.query(pts, k=min(k, len(pts)), workers=-1)
    nb = pts[idx] - pts[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    w, v = np.linalg.eigh(cov)
    n = v[:, :, 0]
    curv = w[:, 0] / np.maximum(w.sum(axis=1), 1e-12)
    return n, curv


class Reference:
    """A target point set with normals and a KD-tree."""

    def __init__(self, pts, normals=None, k=12):
        self.pts = np.asarray(pts, np.float64)
        self.tree = cKDTree(self.pts, balanced_tree=False, compact_nodes=False)
        if normals is None:
            normals, _ = estimate_normals(self.pts, k, self.tree)
        self.nrm = normals


def icp(src, ref, T0, max_dist=0.10, iters=20, huber=0.01,
        prior_sigma=None, min_pairs=200, tol=1e-6):
    """Align src (sensor frame) to ref (world) starting from T0.

    prior_sigma = (sigma_pos_m, sigma_rot_rad): pulls the solution toward T0,
    so directions the geometry cannot constrain stay at the odometry value.
    Returns (T, info) with info = {pairs, rms, converged, cond}.
    """
    T = T0.copy()
    src = np.asarray(src, np.float64)
    info = {"pairs": 0, "rms": np.inf, "converged": False, "cond": np.inf}
    xi_total = np.zeros(6)
    # rotations are taken about the source centroid (no lever arm to the world origin)
    c = (src.mean(0) @ T[:3, :3].T + T[:3, 3]) if len(src) else T[:3, 3]
    for it in range(iters):
        p = src @ T[:3, :3].T + T[:3, 3]
        d, j = ref.tree.query(p, k=1, distance_upper_bound=max_dist, workers=1 if len(p) < 20000 else -1)
        ok = np.isfinite(d)
        if ok.sum() < min_pairs:
            break
        p, q, n = p[ok], ref.pts[j[ok]], ref.nrm[j[ok]]
        r = np.einsum("ij,ij->i", p - q, n)
        w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-12))
        J = np.hstack([np.cross(p - c, n), n])      # d r / d [rot about c, trans]
        A = (J * w[:, None]).T @ J
        b = -(J * w[:, None]).T @ r
        if prior_sigma is not None:
            sp, sr = prior_sigma
            P = np.diag([1 / sr**2] * 3 + [1 / sp**2] * 3) * (huber ** 2)
            A = A + P
            b = b - P @ xi_total
        try:
            xi = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            break
        Rw = rotvec_to_R(xi[:3])
        Tn = np.eye(4)
        Tn[:3, :3] = Rw @ T[:3, :3]
        Tn[:3, 3] = Rw @ (T[:3, 3] - c) + c + xi[3:]
        T = Tn
        xi_total += xi
        info.update(pairs=int(ok.sum()), rms=float(np.sqrt(np.mean(r**2))),
                    cond=float(np.linalg.cond(A)))
        # pose uncertainty from the normal matrix, scaled by the residual:
        # a sensor that sees only one far plane is poorly constrained sideways
        try:
            cov = np.linalg.inv(A) * max(float(np.mean(r**2)), 1e-12)
            info["sigma_pos"] = float(np.sqrt(np.clip(np.diag(cov)[3:], 0, None)).max())
        except np.linalg.LinAlgError:
            info["sigma_pos"] = np.inf
        if np.linalg.norm(xi) < tol:
            info["converged"] = True
            break
    return T, info
