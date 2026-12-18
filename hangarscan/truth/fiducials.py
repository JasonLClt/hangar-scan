"""TRUTH SIDE. Floor fiducials (AprilTag decals on a 1 m grid, surveyed at installation).

The MotionCam-3D outputs a grayscale texture image aligned with its depth map,
so tags on the floor inside a scanner frame are detected in that image and
their 3D centre is read from the depth map. The simulator returns the tag
centre in the sensor frame with noise. The pipeline only knows the SURVEYED
tag positions, which differ from the true ones by the survey error.
"""
import numpy as np
from scipy.spatial import cKDTree


class FloorTags:
    def __init__(self, lo_xy, hi_xy, spacing=1.0, survey_sigma=0.0005, rng=None):
        rng = rng or np.random.default_rng(11)
        xs = np.arange(lo_xy[0] + 0.5, hi_xy[0] - 0.4, spacing)
        ys = np.arange(lo_xy[1] + 0.5, hi_xy[1] - 0.4, spacing)
        X, Y = np.meshgrid(xs, ys)
        self.surveyed = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
        err = rng.normal(size=self.surveyed.shape) * survey_sigma
        err[:, 2] *= 0.3
        self.true = self.surveyed + err
        self.tree = cKDTree(self.true[:, :2], balanced_tree=False, compact_nodes=False)
        self.rng = rng

    def detect(self, world, T, half_fov, rng_m=(0.6, 3.78), max_incidence_deg=65.0, sigma_2m=0.0004):
        o, R = T[:3, 3], T[:3, :3]
        idx = np.array(self.tree.query_ball_point(o[:2], rng_m[1]), int)
        if len(idx) == 0:
            return []
        X = self.true[idx]
        v = X - o
        L = np.linalg.norm(v, axis=1)
        vs = v @ R
        ok = (L > rng_m[0]) & (L < rng_m[1]) & (vs[:, 2] > 0)
        ok &= np.abs(np.arctan2(vs[:, 0], vs[:, 2])) < half_fov[0]
        ok &= np.abs(np.arctan2(vs[:, 1], vs[:, 2])) < half_fov[1]
        cos_inc = -v[:, 2] / np.maximum(L, 1e-9)          # floor normal is +z
        ok &= cos_inc > np.cos(np.radians(max_incidence_deg))
        if not ok.any():
            return []
        idx, X, v, L, vs = idx[ok], X[ok], v[ok], L[ok], vs[ok]
        hit, dist, _, _ = world.raycast(o, v / L[:, None], rng_m[1] + 0.1)
        vis = hit & (np.abs(dist - L) < 0.02)
        out = []
        for i, p, l in zip(idx[vis], vs[vis], L[vis]):
            sig = sigma_2m * (l / 2.0) ** 2
            out.append((int(i), (p + self.rng.normal(size=3) * sig).astype(np.float64)))
        return out
