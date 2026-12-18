"""Occupancy map built only from sensed returns.

Cells: UNKNOWN (never observed), FREE (a ray passed through), OCCUPIED (an
object return landed in it). Planning treats UNKNOWN as unsafe, like SLAM in
a space without a map.
"""
import numpy as np

UNKNOWN, FREE, OCC = 0, 1, 2


class Occupancy:
    def __init__(self, lo, hi, res=0.25):
        self.lo = np.asarray(lo, float)
        self.res = res
        self.shape = np.ceil((np.asarray(hi) - self.lo) / res).astype(int) + 1
        self.state = np.zeros(self.shape, np.uint8)
        self.hits = np.zeros(self.shape, np.uint16)

    def idx(self, p):
        return np.floor((p - self.lo) / self.res).astype(np.int64)

    def inside(self, ijk):
        return np.all((ijk >= 0) & (ijk < self.shape), axis=-1)

    def integrate(self, origin, pts_world, is_object, max_rays=60000, rng=None):
        """Carve free space along rays, mark object returns occupied."""
        origin = np.asarray(origin, float)
        pts = np.asarray(pts_world, float)
        if len(pts) > max_rays:
            sel = (rng or np.random.default_rng()).choice(len(pts), max_rays, replace=False)
            pts, is_object = pts[sel], is_object[sel]
        v = pts - origin
        L = np.linalg.norm(v, axis=1)
        u = v / np.maximum(L, 1e-9)[:, None]
        step = self.res * 0.5
        nmax = int(np.ceil(L.max() / step)) if len(L) else 0
        for k0 in range(0, nmax, 64):
            ks = np.arange(k0, min(k0 + 64, nmax)) * step
            # free up to 0.15 m before the return
            m = ks[None, :] < (L[:, None] - 0.15)
            if not m.any():
                continue
            P = origin + u[:, None, :] * ks[None, :, None]
            ijk = self.idx(P[m])
            ok = self.inside(ijk)
            ijk = ijk[ok]
            cur = self.state[tuple(ijk.T)]
            # never overwrite an occupied cell with free from a single ray
            ijk = ijk[cur != OCC]
            self.state[tuple(ijk.T)] = FREE
        ijk = self.idx(pts[is_object])
        ok = self.inside(ijk)
        ijk = ijk[ok]
        np.add.at(self.hits, tuple(ijk.T), 1)
        self.state[tuple(ijk.T)] = OCC

    def mark_free_box(self, lo, hi):
        a = np.clip(self.idx(np.asarray(lo)), 0, self.shape - 1)
        b = np.clip(self.idx(np.asarray(hi)), 0, self.shape - 1)
        sl = tuple(slice(a[i], b[i] + 1) for i in range(3))
        cur = self.state[sl]
        self.state[sl] = np.where(cur == OCC, OCC, FREE)

    def occupied_points(self):
        ijk = np.argwhere(self.state == OCC)
        return self.lo + (ijk + 0.5) * self.res

    def clearance_field(self, unknown_is_blocked=True, floor_z=0.0):
        """Euclidean distance (m) from each cell to the nearest blocked cell.
        Cells within 0.6 m of the floor are never 'unknown': lidar rays stop just
        short of the floor, so that band stays unobserved, and the floor itself is
        in the hangar map. Drones fly at 1.4 m or higher; rovers check that band
        with their own clearance test."""
        from scipy.ndimage import distance_transform_edt
        blocked = self.state == OCC
        if getattr(self, "static", None) is not None:
            blocked |= self.static            # hangar structure from the model
        # the map box is the hangar interior: its side walls are obstacles
        blocked[:2, :, :] = True; blocked[-2:, :, :] = True
        blocked[:, :2, :] = True; blocked[:, -2:, :] = True
        if unknown_is_blocked:
            unk = self.state == UNKNOWN
            kf = int(np.floor((floor_z + 0.60 - self.lo[2]) / self.res))
            unk[:, :, :max(kf, 0)] = False
            blocked |= unk
        return distance_transform_edt(~blocked) * self.res
