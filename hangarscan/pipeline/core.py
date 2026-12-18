"""PIPELINE SIDE. Never imports hangarscan.truth and never opens the object STL.

Receives only what real hardware gives: lidar and scanner frames in the
sensor frame, odometry increments, gimbal angles. Estimates every pose itself.
"""
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from ..geom import inv, perturb, rotvec_to_R, transform
from .hangar_map import HangarMap
from .icp import Reference, estimate_normals, icp
from .occupancy import OCC, Occupancy
from .surfels import build_surfels, merge_surfels, remove_isolated


CURV_RESIDUAL = 0.2     # fraction of the curvature bias the quadratic fit leaves behind
# The per-point sigma above models noise and curvature. Measured against ground
# truth, anchor points sit about 4.6 mm from the real surface, and trusting them
# at that level drags frames around where the anchor itself is locally wrong.
# Scaling the sigma up by 8 was the best of 1x, 3x, 8x and 20x measured on full
# 787 runs: weaker than that loses bulk accuracy, stronger creates outliers.
ANCHOR_SIGMA_SCALE = 8.0
ANCHOR_CALIB_MAX = 0.004   # a mount must localise itself to this to anchor the cloud


def voxel_down(pts, size, extra=None):
    q = np.floor(pts / size).astype(np.int64)
    key = (q[:, 0] << 42) ^ (q[:, 1] << 21) ^ (q[:, 2] & 0x1FFFFF)
    _, inv_idx, cnt = np.unique(key, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv_idx, pts)
    out /= cnt[:, None]
    if extra is None:
        return out
    e = np.zeros((len(cnt), extra.shape[1]))
    np.add.at(e, inv_idx, extra)
    return out, e / cnt[:, None]


_d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
              + [[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], float)
DIR_BINS = _d / np.linalg.norm(_d, axis=1, keepdims=True)    # 14 view-direction bins


class DenseModel:
    """Spatial hash of registered scanner points (1 cm), used as ICP target."""

    def __init__(self, cell=1.0):
        self.cell = cell
        self.cells = {}

    def add(self, pts, nrm):
        k = np.floor(pts / self.cell).astype(np.int64)
        key = (k[:, 0] * 1000003 + k[:, 1]) * 1000003 + k[:, 2]
        order = np.argsort(key)
        key, pts, nrm = key[order], pts[order], nrm[order]
        starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
        ends = np.r_[starts[1:], len(key)]
        for s, e in zip(starts, ends):
            self.cells.setdefault(int(key[s]), []).append((pts[s:e], nrm[s:e]))

    def query_box(self, lo, hi):
        a = np.floor(lo / self.cell).astype(int)
        b = np.floor(hi / self.cell).astype(int)
        P, N = [], []
        for i in range(a[0], b[0] + 1):
            for j in range(a[1], b[1] + 1):
                for k in range(a[2], b[2] + 1):
                    for p, n in self.cells.get((i * 1000003 + j) * 1000003 + k, ()):
                        P.append(p)
                        N.append(n)
        if not P:
            return None, None
        return np.concatenate(P), np.concatenate(N)


class RobotEstimate:
    def __init__(self, kind, T0):
        self.kind = kind
        self.T = T0.copy()
        self.n_loc = 0
        self.loc_fail = 0
        self.dist_since_fix = 0.0      # odometry distance since the last accepted lidar fix
        self.good_streak = 0


class Pipeline:
    def __init__(self, hangar_stl, workdir, log=print, rng=None):
        self.log = log
        self.rng = rng or np.random.default_rng(0)
        t = time.time()
        self.hangar = HangarMap(hangar_stl)
        self.occ = Occupancy(self.hangar.interior_lo, self.hangar.interior_hi, 0.25)
        # Fixed hangar structure (columns, bracing, door frames, roof trusses) is
        # known from the hangar model. It is not drawn into the occupancy map by
        # the lidars (those returns are explained by the model and filtered out),
        # so it is added here as a static obstacle for path planning.
        hs = self.hangar.samples
        hs = hs[hs[:, 2] > 0.05]
        ijk = self.occ.idx(hs)
        ok = self.occ.inside(ijk)
        self.occ.static = np.zeros(self.occ.shape, bool)
        self.occ.static[tuple(ijk[ok].T)] = True
        self.log(f"[pipeline] hangar map ready ({time.time() - t:.1f} s)")
        self.workdir = workdir
        os.makedirs(os.path.join(workdir, "frames"), exist_ok=True)
        self.roof = {}               # id -> (T_nominal, [frames])
        self.roof_obj = []           # object returns from the fixed lidars (for the anchor)
        self.roof_rng = []           # measurement range of each of those returns
        self.low_pts = []            # floor-band returns (x, y, z, range) for low-object search
        self.roof_anchor_ok = {}     # which fixed lidars are accurate enough to anchor
        self.roof_sigma = {}         # each fixed lidar's self-estimated mount uncertainty
        self.fiducials = None        # surveyed floor tag positions: id -> xyz
        # rover lidar returns as an underside anchor: tested, made RMS worse
        # (rover x/y error of 1-2 cm shifts sloped surfaces), so off by default
        self.rover_anchor = False
        self.robots = {}
        self.lidar_obj_pts, self.lidar_obj_org = [], []     # from roof (absolute)
        self.mobile_obj_pts, self.mobile_obj_org = [], []   # from robot lidars
        self.dense = DenseModel()
        self.cov_vox = {}            # 0.15 m voxel key -> dense point count
        self.dense_pts, self.dense_org = [], []   # 5 cm sample of scanner points (surfaces found by scanning)
        self.frames = []             # metadata of scanner frames
        self.loc_ref = None
        self._journal = None
        self._lidar_rel_rover = np.eye(4)
        self._lidar_rel_rover[2, 3] = 0.45
        self.abs_ref = None

    # ------------------------------------------------------------ roof lidars
    def add_roof_frame(self, sid, T_nominal, pts_s):
        self.roof.setdefault(sid, [T_nominal, []])[1].append(pts_s)

    def calibrate_and_search(self):
        """Refine each roof-lidar mount pose by ICP against the hangar STL, then
        extract object points (returns that the hangar map does not explain)."""
        ref = self.hangar.reference()
        for sid, (Tn, frames) in self.roof.items():
            P = np.concatenate(frames).astype(np.float64)
            # Calibrate on hangar returns only. A unit mounted upright on a column
            # looks up into the object, so most of its returns are the object and
            # not the map; fitting those to the hangar drags the mount pose off by
            # a centimetre. Returns the nominal pose already places near hangar
            # structure are the ones that carry mount information.
            pw = transform(Tn, P)
            on_hangar = self.hangar.is_hangar(pw)
            src = P[on_hangar] if on_hangar.sum() > 2000 else P
            sub = src[self.rng.choice(len(src), min(len(src), 40000), replace=False)]
            T, info = icp(sub, ref, Tn, max_dist=0.5, iters=15, huber=0.05)
            T, info = icp(sub, ref, T, max_dist=0.15, iters=20, huber=0.03)
            frac = float(on_hangar.mean())
            moved = np.linalg.norm(T[:3, 3] - Tn[:3, 3]) * 1000
            self.log(f"[roof] {sid}: calibrated vs hangar on {frac*100:.0f}% of returns, "
                     f"shift {moved:.1f} mm, residual {info['rms']*1000:.0f} mm, {info['pairs']} pairs")
            self.roof[sid][0] = T
            # Only well-constrained mounts may act as an absolute reference. A unit
            # on a 5 m column sees mainly the far roof plane, which fixes its height
            # but barely fixes it sideways, so its own normal matrix reports a large
            # horizontal uncertainty. Such a unit still drives search, mapping and
            # view planning, where a centimetre does not matter.
            self.roof_sigma[sid] = float(info.get("sigma_pos", np.inf))
            for f in frames:
                pw = transform(T, f.astype(np.float64))
                m = ~self.hangar.is_hangar(pw)
                self.occ.integrate(T[:3, 3], pw, m, rng=self.rng)
                self.lidar_obj_pts.append(pw[m])
                self.lidar_obj_org.append(np.repeat(T[None, :3, 3], m.sum(), 0))
                if self.roof_anchor_ok.get(sid, True):
                    self.roof_obj.append(pw[m].astype(np.float32))
                    self.roof_rng.append(np.linalg.norm(f[m], axis=1).astype(np.float32))
                    self._keep_low(pw, f)
            self.roof[sid][1] = []                 # raw frames no longer needed
        pts = np.concatenate(self.lidar_obj_pts)
        self.obj_pts, self.obj_org = self._cluster_object(pts, np.concatenate(self.lidar_obj_org))
        # single-return cells may be thin parts (struts, antennas): mark them unknown, not free
        self.occ.state[(self.occ.state == 2) & (self.occ.hits < 2)] = 0
        found = self.object_found() or self._low_object()
        if found:
            lo, hi = self.obj_pts.min(0), self.obj_pts.max(0)
            self.log(f"[search] object found: {len(self.obj_pts)} lidar points, "
                     f"extent {np.round(hi - lo, 2).tolist()} m, centre {np.round((lo + hi) / 2, 2).tolist()}")
            self.obj_lo, self.obj_hi = lo, hi
        else:
            self.log("[search] no object returns found")
        self._rebuild_refs()
        return found

    def _keep_low(self, pw, f):
        """Keep returns in the floor band (z < 0.6 m, away from walls and columns).
        An object shorter than the 0.25 m lidar floor band never shows up in the
        occupancy search, but it does lift the mean height of the floor returns
        where it sits."""
        z = pw[:, 2]
        m = (z > -0.3) & (z < 0.6)
        if not m.any():
            return
        q = pw[m]
        q = q[~self.hangar.is_structure(q)] if len(q) else q
        r = np.linalg.norm(np.asarray(f)[m], axis=1)
        if len(q) != len(r):                       # structure filter dropped some
            keep = ~self.hangar.is_structure(pw[m])
            r = r[keep]
        self.low_pts.append(np.column_stack([q, r]).astype(np.float32))

    def _low_object(self, cell=0.25, z_min=0.03, flag_score=6.0, peak_min=12.0):
        """Find an object lower than the lidar floor band from floor-height
        statistics. Per 0.25 m floor cell, the mean height of the returns is
        compared with its noise (range noise grows with distance, estimated from
        the data itself in 2 m range bins). The floor is a plane at z = 0 in the
        hangar model. On empty floor the best cell anywhere sits about 5-6 sigma
        up after a minute of data; a 0.3 m part lifts its cell by 20 sigma. So
        the strongest raised patch is accepted when its peak is at least 12
        sigma and at least twice the best cell anywhere else."""
        if not self.low_pts:
            return False
        L = np.concatenate(self.low_pts).astype(np.float64)
        L = L[L[:, 3] <= 25.0]
        if len(L) < 1000:
            return False
        z, r = L[:, 2], L[:, 3]
        rb = np.minimum((r / 2.0).astype(int), 20)
        sig = np.full(21, np.nan)
        for b in range(21):
            zb = z[(rb == b) & (np.abs(z) < 0.3)]
            if len(zb) > 200:
                sig[b] = 1.4826 * np.median(np.abs(zb - np.median(zb)))
        good = np.isfinite(sig)
        if not good.any():
            return False
        sig = np.interp(np.arange(21), np.where(good)[0], sig[good])
        w = 1.0 / np.maximum(sig[rb], 0.005) ** 2
        ij = np.floor(L[:, :2] / cell).astype(np.int64)
        lo = ij.min(0); ij -= lo
        shp = ij.max(0) + 1
        lin = ij[:, 0] * shp[1] + ij[:, 1]
        zc = np.clip(z, -0.15, 0.4)            # one stray return must not lift a cell
        W = np.bincount(lin, w, shp[0] * shp[1])
        Z = np.bincount(lin, w * zc, shp[0] * shp[1])
        N = np.bincount(lin, minlength=shp[0] * shp[1])
        mean = np.where(W > 0, Z / np.maximum(W, 1e-12), 0.0)
        score = (mean * np.sqrt(W)) * (N >= 6) * (mean > z_min)
        S2 = score.reshape(shp)
        from scipy.ndimage import binary_dilation, label
        lab, n = label(S2 > flag_score, structure=np.ones((3, 3)))
        if n == 0:
            self.log(f"[search] low-object check: best floor cell {score.max():.1f} sigma, nothing raised")
            return False
        peaks = np.array([S2[lab == l].max() for l in range(1, n + 1)])
        best = int(np.argmax(peaks)) + 1
        reg = binary_dilation(lab == best, np.ones((5, 5)))
        rest = float(S2[~reg].max()) if (~reg).any() else 0.0
        pk = float(peaks[best - 1])
        if pk < peak_min or pk < 2.0 * rest:
            self.log(f"[search] low-object check: best patch {pk:.1f} sigma vs {rest:.1f} elsewhere, not yet decisive")
            return False
        sel = binary_dilation(lab == best, np.ones((3, 3))).ravel()[lin] & (z > 0.02)
        P = L[sel, :3]
        if len(P) < 10:
            return False
        self.obj_pts = P
        self.obj_org = np.repeat(np.array([[0.0, 0.0, 12.0]]), len(P), 0)
        cells = np.argwhere(lab == best)
        c = (cells.mean(0) + lo + 0.5) * cell
        self.log(f"[search] low object found from floor-height statistics: {len(cells)} raised "
                 f"cells near ({c[0]:.2f}, {c[1]:.2f}), peak {pk:.1f} sigma "
                 f"(best elsewhere {rest:.1f}), mean height {mean.reshape(shp)[lab == best].max()*1000:.0f} mm")
        return True

    def object_found(self, min_pts=30):
        if len(self.obj_pts) <= min_pts:
            return False
        # a few dozen returns just above the floor band can be range noise from
        # far units (sigma 6-8 cm at 20-25 m); such a weak low cluster is left
        # to the floor-height test, which can tell noise from a real part
        if len(self.obj_pts) < 300 and self.obj_pts[:, 2].max() < 0.6:
            return False
        return True

    def _cluster_object(self, pts, org, min_hits=3, floor_clear=0.25):
        """Keep returns in the largest connected cluster of repeatedly hit cells
        (plus clusters within 2 m of it). Lidar floor noise and stray returns form
        isolated cells; the test object is one connected body."""
        from scipy.ndimage import label
        occ = self.occ
        ijk = np.clip(occ.idx(pts), 0, occ.shape - 1)
        ok = (occ.hits[tuple(ijk.T)] >= min_hits) & (pts[:, 2] > floor_clear)
        mask = np.zeros(occ.shape, bool)
        mask[tuple(ijk[ok].T)] = True
        lab, n = label(mask, structure=np.ones((3, 3, 3)))
        if n == 0:
            return pts[:0], org[:0]
        sizes = np.bincount(lab.ravel())[1:]
        big = int(np.argmax(sizes)) + 1
        if sizes[big - 1] < 3:
            return pts[:0], org[:0]
        cells = np.argwhere(lab == big)
        lo, hi = cells.min(0) - 8, cells.max(0) + 8          # 2 m margin
        keep_labels = {big}
        for l in range(1, n + 1):
            if l == big or sizes[l - 1] < 2:
                continue
            c = np.argwhere(lab == l)
            if np.all(c.min(0) <= hi) and np.all(c.max(0) >= lo):
                keep_labels.add(l)
        lab_pts = lab[tuple(ijk.T)]
        sel = ok & np.isin(lab_pts, list(keep_labels))
        return pts[sel], org[sel]

    def add_search_frames(self, frames_by_sensor):
        """More roof-lidar data when the object was not found yet (small parts)."""
        for sid, frames in frames_by_sensor.items():
            T = self.roof[sid][0]
            for f in frames:
                pw = transform(T, f.astype(np.float64))
                m = ~self.hangar.is_hangar(pw)
                self.occ.integrate(T[:3, 3], pw, m, max_rays=5000, rng=self.rng)
                self.lidar_obj_pts.append(pw[m])
                self.lidar_obj_org.append(np.repeat(T[None, :3, 3], m.sum(), 0))
                if self.roof_anchor_ok.get(sid, True):
                    self.roof_obj.append(pw[m].astype(np.float32))
                    self.roof_rng.append(np.linalg.norm(np.asarray(f)[m], axis=1).astype(np.float32))
                    self._keep_low(pw, f)
        pts = np.concatenate(self.lidar_obj_pts)
        self.obj_pts, self.obj_org = self._cluster_object(pts, np.concatenate(self.lidar_obj_org))
        if self.object_found() or self._low_object():
            lo, hi = self.obj_pts.min(0), self.obj_pts.max(0)
            self.obj_lo, self.obj_hi = lo, hi
            self.log(f"[search] object found: {len(self.obj_pts)} lidar points, "
                     f"extent {np.round(hi - lo, 2).tolist()} m, centre {np.round((lo + hi) / 2, 2).tolist()}")
            self._rebuild_refs()
            return True
        return False

    def _rebuild_refs(self):
        """Localisation reference = hangar surface + object lidar map."""
        H = self.hangar.reference(stride=6)
        if len(self.obj_pts):
            op = voxel_down(self.obj_pts, 0.08)
            on, _ = estimate_normals(op, k=16)
            P = np.vstack([H.pts, op])
            N = np.vstack([H.nrm, on])
        else:
            P, N = H.pts, H.nrm
        self.loc_ref = Reference(P, N)
        self.build_anchor()

    def add_roof_object_frame(self, sid, pts_s):
        """Roof lidars keep running during the mission; their object returns
        densify the absolute anchor surface."""
        T = self.roof[sid][0]
        if not self.roof_anchor_ok.get(sid, True):
            return
        pw = transform(T, pts_s.astype(np.float64))
        m = ~self.hangar.is_hangar(pw)
        self.roof_obj.append(pw[m].astype(np.float32))
        self.roof_rng.append(np.linalg.norm(np.asarray(pts_s)[m], axis=1).astype(np.float32))

    def build_anchor(self, radius=0.30, k=400, n_seeds=250000, min_pts=25, max_range=25.0):
        """Absolute anchor surface from roof-lidar returns.

        Each anchor point is built from the raw returns within `radius` of a seed.
        The centroid of those returns is pulled toward the inside of a curved
        surface by about r^2/(2R), which is 4.5 mm on a 1 m radius at r = 0.3 m.
        So a local quadratic surface is fitted in the patch frame and the anchor
        point is placed on that surface, not at the centroid. The fit also gives
        the local curvature, which sets a per-point sigma: flat patches (fuselage
        sides, wings, floorpan) are trusted at the few-mm level, tight curves
        (leading edges, nacelle lips) are trusted much less."""
        if not self.roof_obj:
            self.abs_ref = None
            return
        O = np.concatenate(self.roof_obj).astype(np.float64)
        # A Mid-360 is rated to 40 m at 10% reflectivity, and its range noise and
        # 0.15 deg angular noise both grow with distance: at 45 m the beam has
        # smeared over more than 100 mm. The upright column units see right across
        # the hangar, so returns taken beyond max_range are dropped from the
        # anchor surface. They still count for search, mapping and planning.
        if self.roof_rng:
            rr = np.concatenate(self.roof_rng).astype(np.float64)
            if len(rr) == len(O):
                O = O[rr <= max_range]
        ijk = self.occ.idx(O)
        ok = self.occ.inside(ijk)
        ok[ok] = self.occ.hits[tuple(ijk[ok].T)] >= 2
        O = O[ok]
        if len(O) < 1000:
            self.abs_ref = None
            return
        tree = cKDTree(O, balanced_tree=False, compact_nodes=False)
        seeds = O[self.rng.choice(len(O), min(n_seeds, len(O)), replace=False)]
        C, Nn, Sg = [], [], []
        for a in range(0, len(seeds), 4000):
            d, idx = tree.query(seeds[a:a + 4000], k=min(k, len(O)),
                                distance_upper_bound=radius, workers=-1)
            valid = np.isfinite(d)
            cnt = valid.sum(1)
            use = cnt >= min_pts
            if not use.any():
                continue
            idx = np.where(valid, idx, 0)[use]
            vm = valid[use][:, :, None]
            nb = O[idx] * vm
            c = nb.sum(1) / cnt[use][:, None]
            X = (O[idx] - c[:, None]) * vm
            cov = np.einsum("nki,nkj->nij", X, X) / cnt[use][:, None, None]
            w, v = np.linalg.eigh(cov)
            nrm = v[:, :, 0]
            t1, t2 = v[:, :, 2], v[:, :, 1]
            # local frame coordinates of the neighbourhood
            u = np.einsum("nki,ni->nk", X, t1)
            vv = np.einsum("nki,ni->nk", X, t2)
            z = np.einsum("nki,ni->nk", X, nrm)
            m = valid[use]
            # least squares z = a + b u + c v + d u^2 + e uv + f v^2 (weighted by validity)
            A = np.stack([np.ones_like(u), u, vv, u * u, u * vv, vv * vv], axis=2) * m[:, :, None]
            zz = z * m
            AtA = np.einsum("nki,nkj->nij", A, A)
            Atz = np.einsum("nki,nk->ni", A, zz)
            AtA += np.eye(6) * 1e-9
            try:
                coef = np.linalg.solve(AtA, Atz[:, :, None])[:, :, 0]
            except np.linalg.LinAlgError:
                coef = np.zeros((len(AtA), 6))
            bad = ~np.isfinite(coef).all(axis=1)
            coef[bad] = 0.0
            # surface point at the patch centre, and its principal curvatures
            c_fit = c + nrm * coef[:, 0:1]
            kap = np.abs(coef[:, 3]) + np.abs(coef[:, 5])          # ~ (k1 + k2) / 2 * 2
            resid = np.sqrt(np.maximum(w[:, 0], 0))                # thickness of the patch
            # sigma: measurement noise of the mean, plus what the curvature correction may miss
            # the quadratic fit removes most of the curvature bias; what is left is
            # a fraction of it (fit residual on a real surface, not a paraboloid)
            sigma = np.sqrt((resid / np.sqrt(cnt[use])) ** 2
                            + (CURV_RESIDUAL * 0.5 * kap * radius ** 2) ** 2) + 0.0015
            C.append(c_fit)
            Nn.append(nrm)
            Sg.append(sigma)
        if not C:
            self.abs_ref = None
            return
        self.abs_ref = Reference(np.concatenate(C), np.concatenate(Nn))
        self.abs_ref.sigma = np.clip(np.concatenate(Sg) * ANCHOR_SIGMA_SCALE, 0.004, 0.30)
        sg = self.abs_ref.sigma
        self.log(f"[anchor] {len(O)} roof-lidar returns -> {len(sg)} anchor points, "
                 f"sigma median {np.median(sg)*1000:.1f} mm, 10th pct {np.percentile(sg,10)*1000:.1f} mm")

    # ------------------------------------------------------------ mobile robots
    def add_robot(self, rid, kind, T_dock):
        """Docks are surveyed at installation, so the start pose is known (+-2 mm)."""
        self.robots[rid] = RobotEstimate(kind, T_dock)
        # The dock area is kept clear by procedure, so its unseen cells are taken
        # as free - unless the fixed lidars have seen the object near the dock
        # (the object may be placed anywhere). Then nothing is assumed, unknown
        # stays blocked, and the take-off check keeps that robot docked.
        p = T_dock[:3, 3]
        a = np.clip(self.occ.idx(p - [2.5, 2.5, 0.0]), 0, self.occ.shape - 1)
        b = np.clip(self.occ.idx(p + [2.5, 2.5, 3.5]), 0, self.occ.shape - 1)
        near_obj = (self.occ.state[a[0]:b[0] + 1, a[1]:b[1] + 1, a[2]:b[2] + 1] == OCC).any()
        if near_obj:
            self.log(f"[safety] {rid}: object seen within 2.5 m of its dock, dock area not assumed clear")
        else:
            self.occ.mark_free_box(p - [1.5, 1.5, 0.05], p + [1.5, 1.5, 2.5])

    @staticmethod
    def _on_floor(T):
        """Rovers stand on the floor: z = 0, roll = pitch = 0 (the IMU confirms
        level to about 0.03 deg); only x, y and yaw are estimated."""
        yaw = np.arctan2(T[1, 0], T[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        out = np.eye(4)
        out[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        out[:2, 3] = T[:2, 3]
        return out

    def odometry(self, rid, d_world, dyaw):
        r = self.robots[rid]
        r.dist_since_fix += float(np.linalg.norm(d_world))
        T = r.T.copy()
        T[:3, 3] = T[:3, 3] + d_world
        T[:3, :3] = rotvec_to_R([0, 0, dyaw]) @ T[:3, :3]
        r.T = self._on_floor(T) if r.kind == "rover" else T

    def robot_lidar(self, rid, pts_s, integrate=True):
        """Localise against the map (ICP with an odometry prior), then map."""
        r = self.robots[rid]
        P = pts_s.astype(np.float64)
        # A drone's inverted lidar sees mostly floor, which fixes height and tilt
        # but says nothing about x, y or heading. A plain random subsample is then
        # ~80% floor, and the few wall and object returns left cannot hold the
        # horizontal position, so it drifts by several centimetres over a sortie.
        # Keep a modest floor sample and all the structure we can afford.
        zw = transform(r.T, P)[:, 2]
        fl, up = np.nonzero(zw < 0.15)[0], np.nonzero(zw >= 0.15)[0]
        if len(fl) > 1500:
            fl = self.rng.choice(fl, 1500, replace=False)
        if len(up) > 6000:
            up = self.rng.choice(up, 6000, replace=False)
        P = P[np.r_[fl, up]]
        # prior = odometry uncertainty since the last fix
        sp = 0.03 + 0.015 * r.dist_since_fix
        sr = np.radians(0.3 + 0.03 * r.dist_since_fix)
        T, info = icp(P, self.loc_ref, r.T, max_dist=max(0.6, 3 * sp), iters=8, huber=0.06,
                      prior_sigma=(sp, sr))
        T, info = icp(P, self.loc_ref, T, max_dist=0.2, iters=10, huber=0.03,
                      prior_sigma=(sp, sr))
        jump = np.linalg.norm(T[:3, 3] - r.T[:3, 3])
        dR = T[:3, :3] @ r.T[:3, :3].T
        jump_deg = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        # innovation gate sized to the odometry uncertainty since the last fix
        gate_m = 0.10 + 0.04 * r.dist_since_fix
        gate_deg = 1.0 + 0.10 * r.dist_since_fix
        if r.kind == "rover":
            # localisation happens in the lidar frame (mounted 0.45 m up); keep the body on the floor
            Tb = T @ np.linalg.inv(self._lidar_rel_rover)
            T = self._on_floor(Tb) @ self._lidar_rel_rover
        if info["pairs"] >= 300 and info["rms"] < 0.08 and jump < gate_m and jump_deg < gate_deg:
            r.T = T
            r.n_loc += 1
            r.dist_since_fix = 0.0
            r.good_streak += 1
        else:
            r.loc_fail += 1
            r.good_streak = 0
        # map only with a fresh, accepted fix: a drifting pose would draw phantom surfaces
        if integrate and r.good_streak >= 2:
            pw = transform(r.T, pts_s.astype(np.float64))
            m = ~self.hangar.is_hangar(pw)
            self.occ.integrate(r.T[:3, 3], pw, m, max_rays=6000, rng=self.rng)
            if m.sum() and r.kind == "rover" and self.rover_anchor:
                # a rover's height is exact (floor contact), so its upward-looking
                # returns are an absolute reference for undersides: add them to the anchor pool
                el = np.arcsin(np.clip(pts_s[:, 2] / np.maximum(np.linalg.norm(pts_s, axis=1), 1e-6), -1, 1))
                up = m & (el > np.radians(25)) & (np.linalg.norm(pts_s, axis=1) < 12.0)
                if up.any():
                    self.roof_obj.append(pw[up].astype(np.float32))
                    self.roof_rng.append(np.linalg.norm(pts_s[up], axis=1).astype(np.float32))
            if m.sum():
                op = voxel_down(pw[m], 0.05).astype(np.float32)
                self.mobile_obj_pts.append(op)
                self.mobile_obj_org.append(np.repeat(r.T[None, :3, 3].astype(np.float32), len(op), 0))
        return info

    # ------------------------------------------------------------ scanner frames
    def fiducial_fix(self, rid, T_body_to_scanner, tags, min_tags=3):
        """A floor shot from a rover: solve the body pose from surveyed tags.

        The rover stands on the floor, so z, roll and pitch are known from floor
        contact and the IMU; only x, y and heading are solved here. Tags are
        surveyed to 0.5 mm and their centres are read from the depth map, so a
        3-tag fix is good to about a millimetre - far better than lidar matching
        against hangar walls tens of metres away. Returns the number of tags used.
        """
        if self.fiducials is None or len(tags) < min_tags:
            return 0
        r = self.robots[rid]
        ids = np.array([t[0] for t in tags])
        ps = np.array([t[1] for t in tags])                      # scanner frame
        T0 = r.T @ T_body_to_scanner
        P = transform(T0, ps)[:, :2]                             # current world estimate
        Q = self.fiducials[ids][:, :2]                           # surveyed
        # best rigid 2D transform (Umeyama in the plane)
        cp, cq = P.mean(0), Q.mean(0)
        H = (P - cp).T @ (Q - cq)
        U, _, Vt = np.linalg.svd(H)
        R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[-1] *= -1
            R2 = Vt.T @ U.T
        resid = np.linalg.norm((P - cp) @ R2.T + cq - Q, axis=1)
        if np.median(resid) > 0.02:
            return 0
        yaw = np.arctan2(R2[1, 0], R2[0, 0])
        c, sn = np.cos(yaw), np.sin(yaw)
        W = np.eye(4)
        W[:3, :3] = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        W[:2, 3] = cq - R2 @ cp
        r.T = self._on_floor(W @ r.T)
        r.n_fiducial_fix = getattr(r, "n_fiducial_fix", 0) + 1
        r.fix_resid_mm = float(np.median(resid) * 1000)
        r.dist_since_fix = 0.0
        return len(tags)

    def scanner_frame(self, rid, T_body_to_scanner, pts_s, tags=None, prior=None):
        """Store one structured-light frame at the robot's estimated pose and add
        it to the dense model (used for coverage bookkeeping). Final registration
        is done jointly for all frames in adjust.py: chaining frame-to-frame ICP
        during the run lets errors drift from frame to frame.
        `tags` = floor fiducials seen by the scanner's 2D camera: [(id, xyz_sensor)]."""
        r = self.robots[rid]
        T0 = r.T @ T_body_to_scanner
        P = pts_s.astype(np.float64)
        if len(P) < 500:
            return None
        pw0 = transform(T0, P)
        keep = ~self.hangar.is_structure(pw0)       # keep floor points: they anchor height and tilt
        if keep.sum() < 500:
            return None
        Ps = P[keep]
        ds = voxel_down(Ps, 0.02)                 # sensor frame, 2 cm
        # targets: dense model nearby, the floor plane, the roof-lidar surface
        lo, hi = pw0.min(0) - 0.3, pw0.max(0) + 0.3
        T = T0
        f = {"id": len(self.frames), "rid": rid, "kind": r.kind, "T_est": T0, "T": T,
             "tags": tags or [], "prior": prior,
             "file": os.path.join(self.workdir, "frames", f"{len(self.frames):05d}.npy")}
        np.save(f["file"], P.astype(np.float32))
        # coverage bookkeeping on the 2 cm sample
        w = transform(T, ds)
        obj = w[w[:, 2] > 0.05]
        if len(obj):
            d5 = voxel_down(obj, 0.05).astype(np.float32)
            self.dense_pts.append(d5)
            self.dense_org.append(np.repeat(T[None, :3, 3].astype(np.float32), len(d5), 0))
        # keyed by voxel and by the side the surface was seen from: a scan of
        # one face of a thin part (a mast, a plate, a box wall) must not mark
        # the opposite face as done just because it lies in the same voxel
        q = np.floor(w / 0.15).astype(np.int64)
        vd = T[:3, 3][None] - w
        vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-9)
        db = np.argmax(vd @ DIR_BINS.T, axis=1)
        keys, cnt = np.unique(((q[:, 0] * 100003 + q[:, 1]) * 100003 + q[:, 2]) * 16 + db,
                              return_counts=True)
        cnt = cnt * 4                     # counts in 1 cm-equivalent points
        for k, c in zip(keys.tolist(), cnt.tolist()):
            self.cov_vox[k] = self.cov_vox.get(k, 0) + c
        f["n_pts"] = len(P)
        f["centre"] = w.mean(0)
        f["lo"], f["hi"] = w.min(0), w.max(0)
        self.frames.append(f)
        self._checkpoint(f)
        return f

    # ------------------------------------------------------------ surfels for planning
    def _checkpoint(self, f):
        """Append this frame's metadata to a journal as it is captured.

        A full scan takes tens of minutes. If the process dies part way through,
        the frame point files are on disk but their estimated poses are not, and
        the whole run would be lost. The journal makes the run resumable: pass
        --resume to run.py to adjust and merge what was captured.
        """
        if self._journal is None:
            self._journal = open(os.path.join(self.workdir, "frames.jsonl"), "a", buffering=1)
        rec = {k: f[k] for k in ("id", "rid", "kind", "file", "n_pts")}
        rec["T_est"] = np.asarray(f["T_est"]).round(6).tolist()
        rec["centre"] = np.asarray(f["centre"]).round(4).tolist()
        rec["lo"] = np.asarray(f["lo"]).round(4).tolist()
        rec["hi"] = np.asarray(f["hi"]).round(4).tolist()
        rec["prior"] = list(f["prior"]) if f.get("prior") else None
        rec["tags"] = [[int(i), np.asarray(p).round(5).tolist()] for i, p in (f.get("tags") or [])]
        self._journal.write(json.dumps(rec) + "\n")

    def load_journal(self):
        """Rebuild the frame list from the journal of a run that was cut short."""
        path = os.path.join(self.workdir, "frames.jsonl")
        frames = []
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                r["T_est"] = np.array(r["T_est"])
                r["T"] = r["T_est"].copy()
                for k in ("centre", "lo", "hi"):
                    r[k] = np.array(r[k])
                r["tags"] = [(i, np.array(p)) for i, p in r["tags"]]
                r["prior"] = tuple(r["prior"]) if r["prior"] else None
                frames.append(r)
        self.frames = frames
        return len(frames)

    def surfels(self, include_mobile=True, include_dense=True):
        Cs, Ns = [], []
        C, N, _ = build_surfels(self.obj_pts, self.obj_org)
        if len(C):
            Cs.append(C); Ns.append(N)
        if include_mobile and self.mobile_obj_pts:
            mp = np.concatenate(self.mobile_obj_pts).astype(np.float64)
            mo = np.concatenate(self.mobile_obj_org).astype(np.float64)
            C, N, _ = build_surfels(mp, mo)
            if len(C):
                Cs.append(C); Ns.append(N)
        if include_dense and self.dense_pts:
            dp = np.concatenate(self.dense_pts).astype(np.float64)
            do = np.concatenate(self.dense_org).astype(np.float64)
            C, N, _ = build_surfels(dp, do, size=0.20, min_pts=4)
            if len(C):
                Cs.append(C); Ns.append(N)
        Cs = [c for c in Cs if len(c)]
        Ns = [n for n in Ns if len(n)]
        if not Cs:
            return np.zeros((0, 3)), np.zeros((0, 3))
        C, N = merge_surfels(Cs, Ns)
        return remove_isolated(C, N, min_neighbours=1)

    def dense_covered(self, C, N, min_pts=40):
        """Surfels with dense scanner points within ~0.2 m (their 0.15 m voxel
        or a neighbour). Lidar surfels from mobile robots carry cm-level pose
        error, so a neighbour test stops them from being re-scanned."""
        q = np.floor(np.asarray(C) / 0.15).astype(np.int64)
        # only points seen from the surfel's own side count (direction bins
        # within 60 deg of its normal)
        sides = (np.asarray(N) @ DIR_BINS.T) > 0.5
        tot = np.zeros(len(C))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    base = ((q[:, 0] + dx) * 100003 + (q[:, 1] + dy)) * 100003 + (q[:, 2] + dz)
                    for b in range(len(DIR_BINS)):
                        sel = np.nonzero(sides[:, b])[0]
                        if len(sel):
                            tot[sel] += [self.cov_vox.get(int(k) * 16 + b, 0) for k in base[sel]]
        return tot >= min_pts
