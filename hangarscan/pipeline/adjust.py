"""Global adjustment of all scanner-frame poses (PIPELINE SIDE).

Solves for a small correction xi_i = (rotation, translation) of every frame,
jointly, by Gauss-Newton on four kinds of terms:

  pair    point-to-plane residuals between overlapping frames (internal consistency)
  floor   frame points on the floor must lie on the published floor plane z = 0
  anchor  frame points vs. the roof-lidar object surface (absolute position);
          each lidar point is noisy (cm), but thousands of them per frame pin
          the frame's position along the surface normal
  prior   each frame stays near its registered pose (odometry / localisation)

Directions that the geometry cannot see (sliding along a smooth surface) are
held by the prior, and they also do not move points off the surface.
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from ..geom import rotvec_to_R
from .icp import Reference, estimate_normals, icp

SIG_PAIR = 0.0015      # m, per correspondence (scanner noise)
SIG_FLOOR = 0.0015
SIG_ANCHOR = 0.080     # roof-lidar surface, per correspondence (weak: lidar centroids are biased on curved parts)
SIG_TAG = 0.0008
ANCHOR_ENABLED = True       # floor fiducial centre (detection + survey), per axis
PRIOR_POS, PRIOR_ROT = 0.03, np.radians(0.1)   # lidar localisation gives ~0.05 deg
ROVER_Z, ROVER_TILT = 0.002, np.radians(0.04)     # rover frames: floor contact + IMU level
CONSISTENCY_MAX = 0.0025   # frames whose median disagreement with neighbours exceeds this are "suspect"


def _kd(p):
    return cKDTree(p, balanced_tree=False, compact_nodes=False)


def _down(P, size):
    q = np.floor(P / size).astype(np.int64)
    key = (q[:, 0] << 42) ^ (q[:, 1] << 21) ^ (q[:, 2] & 0x1FFFFF)
    _, idx = np.unique(key, return_index=True)
    return P[idx]


class Block:
    """6x6 / 6x1 accumulators keyed by frame pairs."""

    def __init__(self, n):
        self.n = n
        self.rows, self.cols, self.vals = [], [], []
        self.b = np.zeros(6 * n)

    def add(self, i, j, H):
        r = np.repeat(np.arange(6) + 6 * i, 6)
        c = np.tile(np.arange(6) + 6 * j, 6)
        self.rows.append(r); self.cols.append(c); self.vals.append(H.ravel())

    def matrix(self):
        r = np.concatenate(self.rows); c = np.concatenate(self.cols); v = np.concatenate(self.vals)
        return sp.csr_matrix((v, (r, c)), shape=(6 * self.n, 6 * self.n))


def adjust(pipe, iters=16, log=print, down=0.03,
           levels=(0.06,) * 3 + (0.03,) * 4 + (0.015,) * 4 + (0.008,) * 5, damping=0.05):
    t0 = time.time()
    F = pipe.frames
    n = len(F)
    if n < 2:
        return [f["T"] for f in F], {}
    # frame samples (sensor frame) with normals. Memory grows with frames x
    # samples per frame, so a long mission samples each frame more sparsely
    # (3 cm up to 2000 frames, then wider) to stay inside an 8 GB machine.
    down = down * max(1.0, np.sqrt(n / 2000.0))
    S, Nr = [], []
    for f in F:
        P = np.load(f["file"]).astype(np.float64)
        P = _down(P, down)
        nn, curv = estimate_normals(P, k=10)
        nn[np.einsum("ij,ij->i", nn, -P) < 0] *= -1
        ok = curv < 0.05
        S.append(P[ok]); Nr.append(nn[ok])
    T = [f["T"].copy() for f in F]
    T_prior = [f["T"].copy() for f in F]
    centres = np.array([f["centre"] for f in F])
    lo = np.array([f["lo"] for f in F]); hi = np.array([f["hi"] for f in F])
    # overlapping pairs
    ct = _kd(centres)
    pairs = []
    for i, js in enumerate(ct.query_ball_point(centres, 4.5)):
        for j in js:
            if j > i and np.all(lo[i] - 0.05 <= hi[j]) and np.all(lo[j] - 0.05 <= hi[i]):
                pairs.append((i, j))
    anchor = pipe.abs_ref if ANCHOR_ENABLED else None
    stats = {"frames": n, "pairs": len(pairs)}
    log(f"[adjust] {n} frames, {len(pairs)} overlapping pairs")
    for it, max_d in enumerate(list(levels)[:iters]):
        W = [S[i] @ T[i][:3, :3].T + T[i][:3, 3] for i in range(n)]
        Wn = [Nr[i] @ T[i][:3, :3].T for i in range(n)]
        # rotate each frame about its own centroid (well conditioned, no lever arm)
        Cc = [w.mean(0) if len(w) else T[i][:3, 3] for i, w in enumerate(W)]
        trees = [None] * n
        B = Block(n)
        diag = [np.zeros((6, 6)) for _ in range(n)]
        cost = {"pair": 0.0, "floor": 0.0, "anchor": 0.0}
        npair = 0
        # --- pair terms
        for i, j in pairs:
            if trees[j] is None:
                trees[j] = _kd(W[j])
            d, k = trees[j].query(W[i], k=1, distance_upper_bound=max_d, workers=1)
            ok = np.isfinite(d)
            if ok.sum() < 50:
                continue
            p, q, nq = W[i][ok], W[j][k[ok]], Wn[j][k[ok]]
            # reject pairs whose normals disagree (different sides of a thin part)
            agree = np.einsum("ij,ij->i", Wn[i][ok], nq) > 0.7
            p, q, nq = p[agree], q[agree], nq[agree]
            if len(p) < 50:
                continue
            r = np.einsum("ij,ij->i", p - q, nq)
            hub = np.where(np.abs(r) < 2 * SIG_PAIR, 1.0, 2 * SIG_PAIR / np.abs(r))
            w = hub / SIG_PAIR**2 / max(1.0, len(p) / 400.0)    # cap the weight of one pair
            Ji = np.hstack([np.cross(p - Cc[i], nq), nq])
            Jj = np.hstack([-np.cross(q - Cc[j], nq), -nq])
            Hii = (Ji * w[:, None]).T @ Ji
            Hjj = (Jj * w[:, None]).T @ Jj
            Hij = (Ji * w[:, None]).T @ Jj
            diag[i] += Hii; diag[j] += Hjj
            B.add(i, j, Hij); B.add(j, i, Hij.T)
            B.b[6 * i:6 * i + 6] -= (Ji * w[:, None]).T @ r
            B.b[6 * j:6 * j + 6] -= (Jj * w[:, None]).T @ r
            cost["pair"] += float(np.sum(w * r * r)); npair += len(r)
        # --- unary terms
        for i in range(n):
            g = np.zeros(6)
            p = W[i]
            # floor
            fl = np.abs(p[:, 2]) < max(0.01, 2 * max_d)
            if fl.sum() > 30:
                pf = p[fl]
                nz = np.tile([0, 0, 1.0], (len(pf), 1))
                r = pf[:, 2]
                J = np.hstack([np.cross(pf - Cc[i], nz), nz])
                w = np.full(len(r), 1 / SIG_FLOOR**2 / max(1.0, len(r) / 400.0))
                diag[i] += (J * w[:, None]).T @ J
                g -= (J * w[:, None]).T @ r
                cost["floor"] += float(np.sum(w * r * r))
            # anchor to the roof-lidar surface
            if anchor is not None:
                d, k = anchor.tree.query(p, k=1, distance_upper_bound=0.12, workers=1)
                ok = np.isfinite(d)
                if ok.sum() > 30:
                    pa, qa, na = p[ok], anchor.pts[k[ok]], anchor.nrm[k[ok]]
                    agree = np.abs(np.einsum("ij,ij->i", Wn[i][ok], na)) > 0.8
                    pa, qa, na = pa[agree], qa[agree], na[agree]
                    if len(pa) > 30:
                        r = np.einsum("ij,ij->i", pa - qa, na)
                        sg = (anchor.sigma[k[ok][agree]] if hasattr(anchor, "sigma")
                              else np.full(len(r), SIG_ANCHOR))
                        hub = np.where(np.abs(r) < 2 * sg, 1.0, 2 * sg / np.abs(r))
                        w = hub / sg**2
                        J = np.hstack([np.cross(pa - Cc[i], na), na])
                        diag[i] += (J * w[:, None]).T @ J
                        g -= (J * w[:, None]).T @ r
                        cost["anchor"] += float(np.sum(w * r * r))
            # floor fiducials seen in this frame: surveyed position is known
            tags = F[i].get("tags") or []
            if tags and pipe.fiducials is not None:
                ids = np.array([t[0] for t in tags])
                ps = np.array([t[1] for t in tags])
                pw = ps @ T[i][:3, :3].T + T[i][:3, 3]
                X = pipe.fiducials[ids]
                r = (pw - X).ravel()
                a = pw - Cc[i]
                J = np.zeros((3 * len(ps), 6))
                for k in range(len(ps)):
                    ax, ay, az = a[k]
                    J[3 * k:3 * k + 3, :3] = -np.array([[0, -az, ay], [az, 0, -ax], [-ay, ax, 0]])
                    J[3 * k:3 * k + 3, 3:] = np.eye(3)
                w = 1 / SIG_TAG**2
                diag[i] += w * J.T @ J
                g -= w * J.T @ r
                cost["tags"] = cost.get("tags", 0.0) + float(w * r @ r)
            # prior toward the registered pose (rotation, and position of the centroid)
            dR = T[i][:3, :3] @ T_prior[i][:3, :3].T
            ang = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / 2
            c_prior = T_prior[i][:3, :3] @ (T[i][:3, :3].T @ (Cc[i] - T[i][:3, 3])) + T_prior[i][:3, 3]
            dt = Cc[i] - c_prior
            pr = F[i].get("prior")
            if pr is not None:
                # frame taken from a station fixed on surveyed floor fiducials
                Pm = np.diag([1 / pr[1]**2] * 3 + [1 / pr[0]**2] * 3)
            elif F[i].get("kind") == "rover":
                # floor-standing robot: height, roll and pitch are known absolutely
                Pm = np.diag([1 / ROVER_TILT**2] * 2 + [1 / PRIOR_ROT**2] + [1 / PRIOR_POS**2] * 2 + [1 / ROVER_Z**2])
            else:
                Pm = np.diag([1 / PRIOR_ROT**2] * 3 + [1 / PRIOR_POS**2] * 3)
            diag[i] += Pm
            g -= Pm @ np.r_[ang, dt]
            B.b[6 * i:6 * i + 6] += g
            B.add(i, i, diag[i])
        H = B.matrix()
        # Levenberg-Marquardt damping: scale the diagonal so that weakly
        # constrained frames take short, safe steps
        H = H + sp.diags(H.diagonal() * damping + 1e-6)
        xi = spla.spsolve(H.tocsc(), B.b)
        step = np.abs(xi).reshape(n, 6)
        stats.setdefault("max_step_mm", []).append(round(float(step[:, 3:].max()) * 1000, 2))
        for i in range(n):
            x = xi[6 * i:6 * i + 6]
            Rw = rotvec_to_R(x[:3])
            Tn = np.eye(4)
            Tn[:3, :3] = Rw @ T[i][:3, :3]
            Tn[:3, 3] = Rw @ (T[i][:3, 3] - Cc[i]) + Cc[i] + x[3:]
            T[i] = Tn
        log(f"[adjust] iter {it+1}: max_d {max_d*1000:.0f} mm, {npair} pair residuals, "
            f"cost pair {cost['pair']:.3g} floor {cost['floor']:.3g} anchor {cost['anchor']:.3g} tags {cost.get('tags', 0):.3g}, "
            f"max step {step[:, 3:].max()*1000:.1f} mm / {np.degrees(step[:, :3].max()):.3f} deg")
    # consistency of each frame with its overlapping neighbours, after adjustment
    W = [S[i] @ T[i][:3, :3].T + T[i][:3, 3] for i in range(n)]
    Wn = [Nr[i] @ T[i][:3, :3].T for i in range(n)]
    trees = {}
    cons = np.full(n, np.nan)
    nbr = {i: [] for i in range(n)}
    for i, j in pairs:
        nbr[i].append(j); nbr[j].append(i)
    for i in range(n):
        rs = []
        for j in nbr[i]:
            if j not in trees:
                trees[j] = _kd(W[j]) if len(W[j]) else None
            if trees[j] is None or len(W[i]) == 0:
                continue
            d, k = trees[j].query(W[i], k=1, distance_upper_bound=0.03, workers=1)
            ok = np.isfinite(d)
            if ok.sum() < 30:
                continue
            agree = np.einsum("ij,ij->i", Wn[i][ok], Wn[j][k[ok]]) > 0.7
            r = np.abs(np.einsum("ij,ij->i", W[i][ok][agree] - W[j][k[ok]][agree], Wn[j][k[ok]][agree]))
            if len(r) >= 30:
                rs.append(np.median(r))
        if rs:
            cons[i] = float(np.median(rs))
    # Rescue pass: a frame that disagrees with its neighbours is re-registered on
    # its own against the surface built from the frames that do agree. A global
    # solve spreads one bad frame's pull over the whole graph; fixing it alone
    # does not. Only an improvement is kept.
    good = np.nan_to_num(cons, nan=0.0) <= CONSISTENCY_MAX
    n_rescued = 0
    for i in np.nonzero(~good)[0]:
        ref_pts, ref_nrm = [], []
        for j in nbr[i]:
            if good[j] and len(W[j]):
                ref_pts.append(W[j]); ref_nrm.append(Wn[j])
        if not ref_pts or len(S[i]) < 50:
            continue
        R = Reference(np.concatenate(ref_pts), np.concatenate(ref_nrm))
        Tn, info = icp(S[i], R, T[i], max_dist=0.05, iters=25, huber=0.003,
                       prior_sigma=(0.05, np.radians(0.5)), min_pairs=50)
        if info["pairs"] < 50:
            continue
        p_new = S[i] @ Tn[:3, :3].T + Tn[:3, 3]
        dd, kk = R.tree.query(p_new, k=1, distance_upper_bound=0.03, workers=1)
        ok = np.isfinite(dd)
        if ok.sum() < 50:
            continue
        new_c = float(np.median(np.abs(np.einsum("ij,ij->i", p_new[ok] - R.pts[kk[ok]], R.nrm[kk[ok]]))))
        if new_c < cons[i] * 0.7:
            T[i] = Tn
            cons[i] = new_c
            n_rescued += 1
    if n_rescued:
        log(f"[adjust] rescued {n_rescued} frames by re-registering them on their consistent neighbours")
    stats["rescued_frames"] = n_rescued
    stats["consistency_mm"] = [None if np.isnan(c) else round(c * 1000, 2) for c in cons]
    bad = np.nan_to_num(cons, nan=0.0) > CONSISTENCY_MAX
    stats["inconsistent_frames"] = int(bad.sum())
    log(f"[adjust] {int(bad.sum())} of {n} frames disagree with their neighbours by > {CONSISTENCY_MAX*1000:.1f} mm")
    stats["adjust_s"] = round(time.time() - t0, 1)
    return T, stats
