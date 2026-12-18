"""TRUTH SIDE. Simulated sensors.

Each sensor takes its TRUE pose (known only to the simulator) and returns what
the real product outputs: points in the sensor's own frame, with noise.
Noise values come from config/sensors.yaml (realistic, worse than datasheet).
"""
import numpy as np

from ..geom import transform


class MotionCamSim:
    """Photoneo MotionCam-3D L+ : pinhole ray grid, range gate, incidence cutoff,
    range-dependent noise, fixed per-unit calibration bias, random dropout."""

    def __init__(self, cfg, rng, grid=(560, 400)):
        s = cfg["sim"]
        self.rng = rng
        self.rmin, self.rmax = s["range_m"]
        self.sigma0 = s["noise_sigma_mm"] / 1000.0
        self.z_ref = 1.944
        self.cos_cut = np.cos(np.radians(s["incidence_cutoff_deg"]))
        self.dropout = s["dropout_fraction"]
        fx, fy = np.radians(cfg["fov_deg"])
        w, h = grid
        u = np.tan(fx / 2) * np.linspace(-1, 1, w)
        v = np.tan(fy / 2) * np.linspace(-1, 1, h)
        U, V = np.meshgrid(u, v)
        d = np.stack([U.ravel(), V.ravel(), np.ones(U.size)], axis=1)
        self.dirs_s = d / np.linalg.norm(d, axis=1, keepdims=True)
        b = rng.normal(size=3)
        self.bias = b / np.linalg.norm(b) * s["calib_bias_mm"] / 1000.0

    def capture(self, world, T_true):
        R, o = T_true[:3, :3], T_true[:3, 3]
        dirs_w = self.dirs_s @ R.T
        hit, dist, nrm, mid = world.raycast(o, dirs_w, self.rmax)
        cosi = -np.einsum("ij,ij->i", dirs_w, nrm)
        ok = hit & (dist >= self.rmin) & (cosi >= self.cos_cut)
        ok &= self.rng.random(len(ok)) >= self.dropout
        d = dist[ok]
        z = d * self.dirs_s[ok, 2]
        sigma = self.sigma0 * (z / self.z_ref) ** 2 / np.maximum(cosi[ok], 0.3)
        d_noisy = d + self.rng.normal(size=d.size) * sigma
        pts_s = self.dirs_s[ok] * d_noisy[:, None] + self.bias
        return pts_s.astype(np.float32), mid[ok]


class LivoxSim:
    """Livox Mid-360: random (non-repetitive) directions in a 360 x (-7..52 deg) FOV."""

    def __init__(self, cfg, rng):
        s = cfg["sim"]
        self.rng = rng
        self.rmin, self.rmax = s["range_m"]
        self.n = s["points_per_frame"]
        self.sig_r = s["range_sigma_m"]
        self.sig_a = np.radians(s["angular_sigma_deg"])
        self.drop = s["dropout_fraction"]
        f = cfg["datasheet"]["fov_deg"]
        self.el_lo, self.el_hi = np.radians(f["vertical_min"]), np.radians(f["vertical_max"])

    def _dirs(self, n):
        az = self.rng.uniform(0, 2 * np.pi, n)
        # uniform on the sphere band between the elevation limits
        el = np.arcsin(self.rng.uniform(np.sin(self.el_lo), np.sin(self.el_hi), n))
        return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)

    def capture(self, world, T_true, n=None):
        n = n or self.n
        d_s = self._dirs(n)
        R, o = T_true[:3, :3], T_true[:3, 3]
        hit, dist, _, mid = world.raycast(o, d_s @ R.T, self.rmax)
        ok = hit & (dist >= self.rmin) & (self.rng.random(n) >= self.drop)
        d_s = d_s[ok] + self.rng.normal(size=(ok.sum(), 3)) * self.sig_a
        d_s /= np.linalg.norm(d_s, axis=1, keepdims=True)
        r = dist[ok] + self.rng.normal(size=ok.sum()) * self.sig_r
        return (d_s * r[:, None]).astype(np.float32), mid[ok]


def to_world(T, pts_s):
    return transform(T, pts_s.astype(np.float64))
