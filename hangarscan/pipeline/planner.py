"""View planning on the sensed map only.

1. Candidate views: for each surfel, a scanner pose at the sensor's sweet-spot
   standoff along the normal (drones), or from below at mast height (rovers).
2. Greedy set cover picks the views that see the most still-uncovered surfels.
3. Views are split into one sector per robot, ordered (nearest neighbour +
   2-opt), and linked with collision-free paths (straight line or A*).
Unknown space counts as blocked, so robots only fly where sensors saw free space.
"""
import heapq

import numpy as np
from scipy.spatial import cKDTree

from ..geom import look_at, rotvec_to_R
from .occupancy import OCC, UNKNOWN

CAM_RANGE = (1.40, 3.60)       # inside the 1.30-3.78 m datasheet range
CAM_HALF_FOV = np.radians([52.8 / 2, 39.1 / 2]) * 0.88   # inner 88%: frames still overlap for stitching
COS_INC = np.cos(np.radians(65))


class Planner:
    def __init__(self, occ, drone_margin=1.35, rover_margin=0.85, rover_cam_z=2.5):
        self.occ = occ
        self.clear = occ.clearance_field(unknown_is_blocked=True)
        self.clear_known = occ.clearance_field(unknown_is_blocked=False)
        self.dm, self.rm = drone_margin, rover_margin
        self.rover_z = rover_cam_z

    # ---------- map queries ----------
    def clearance(self, p, field=None):
        f = self.clear if field is None else field
        ijk = self.occ.idx(np.atleast_2d(p))
        ok = self.occ.inside(ijk)
        out = np.zeros(len(ijk))
        out[ok] = f[tuple(ijk[ok].T)]
        return out

    def segment_clear(self, a, b, margin, step=0.2, min_z=None):
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        P = a + (b - a) * np.linspace(0, 1, n)[:, None]
        if min_z is not None and np.any(P[:, 2] < min_z - 1e-6):
            return False
        return bool(np.all(self.clearance(P) >= margin))

    def visible(self, eyes, targets):
        """Ray-march eye->target through the map; blocked by OCCUPIED cells
        except the last 0.5 m (the target's own surface)."""
        eyes, targets = np.atleast_2d(eyes), np.atleast_2d(targets)
        v = targets - eyes
        L = np.linalg.norm(v, axis=1)
        ok = np.ones(len(L), bool)
        step = self.occ.res * 0.7
        nmax = int(L.max() / step) + 1
        for k in range(1, nmax):
            t = k * step
            act = t < L - 0.5
            if not act.any():
                break
            P = eyes[act] + v[act] / L[act, None] * t
            ijk = self.occ.idx(P)
            ins = self.occ.inside(ijk)
            st = np.full(len(P), 0)
            st[ins] = self.occ.state[tuple(ijk[ins].T)]
            blocked = np.zeros(len(L), bool)
            blocked[np.nonzero(act)[0]] = st == OCC
            ok &= ~blocked
        return ok

    # ---------- candidate views ----------
    def drone_candidates(self, C, N, standoffs=(2.5, 2.1, 3.0)):
        tilts = [(0.0, None)] + [(np.radians(a), az) for a in (25, 45)
                                 for az in np.radians(np.arange(0, 360, 60))]
        eyes, dirs, owner = [], [], []
        lo, hi = self.occ.lo + 1.0, self.occ.lo + self.occ.res * (self.occ.shape - 1) - 1.0
        for i, (c, n) in enumerate(zip(C, N)):
            done = False
            for tilt, az in tilts:
                if az is None:
                    v = n
                else:
                    a = np.cross(n, [0, 0, 1.0])
                    if np.linalg.norm(a) < 1e-3:
                        a = np.array([1.0, 0, 0])
                    a /= np.linalg.norm(a)
                    a = rotvec_to_R(n * az) @ a          # spin the tilt axis around n
                    v = rotvec_to_R(a * tilt) @ n
                for s in standoffs:
                    e = c + v * s
                    if e[2] < 1.2 or np.any(e < lo) or np.any(e > hi):
                        continue
                    if self.clearance(e)[0] < self.dm:
                        continue
                    eyes.append(e)
                    dirs.append(-v)
                    owner.append(i)
                    done = True
                    break
                if done:
                    break
        return np.array(eyes).reshape(-1, 3), np.array(dirs).reshape(-1, 3), np.array(owner, int)

    def rover_candidates(self, C, N, mast_heights=(2.5, 2.1, 1.7, 1.3, 1.0)):
        """Underside views from a rover. The telescoping mast is retracted while
        driving and extended at the view, to the highest height (<= 2.5 m) that
        puts the surface in range and leaves the extended mast clear."""
        eyes, dirs, owner = [], [], []
        for i, (c, n) in enumerate(zip(C, N)):
            if n[2] > -0.25:
                continue
            for h in mast_heights:
                t = (h - c[2]) / n[2]
                if t <= 0:
                    continue
                e = c + n * t
                d = np.linalg.norm(e - c)
                if not (CAM_RANGE[0] + 0.1 <= d <= CAM_RANGE[1] - 0.1):
                    continue
                body = np.array([[e[0], e[1], 0.45]])
                if self.clearance(body)[0] < self.rm:
                    continue
                col = np.array([[e[0], e[1], z] for z in np.arange(0.8, h + 0.01, 0.3)] + [[e[0], e[1], h]])
                if np.any(self.clearance(col) < 0.55):
                    continue
                eyes.append(e)
                dirs.append((c - e) / d)
                owner.append(i)
                break
        return np.array(eyes).reshape(-1, 3), np.array(dirs).reshape(-1, 3), np.array(owner, int)

    def tie_views(self, C, N, lo, hi, spacing=5.0, z_max=1.8):
        """Views that hold BOTH object surface and floor fiducials in one frame.

        A floor fiducial is surveyed to 0.5 mm and read by the scanner's texture
        camera to under a millimetre, ten times better than the roof-lidar
        anchor. But a drone scanning the top of a fuselage never sees the floor,
        so without these the cloud can slide along a smooth fuselage.

        The planner walks the object's outline, and wherever sensed surface
        reaches below `z_max` (landing gear, nacelle bottoms, stands, a part
        resting on the floor) it places a view aimed at the floor just outside
        that surface. The camera sits low and close, so the frame holds a floor
        patch with its fiducials in the near half and the structure in the far
        half. Both are checked against the real frustum before the view is kept.
        """
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        if len(C) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        low = np.nonzero(C[:, 2] < z_max)[0]
        if len(low) < 3:
            return np.zeros((0, 3)), np.zeros((0, 3))
        Cl = C[low]
        key = np.floor(Cl[:, :2] / spacing).astype(np.int64)
        _, first = np.unique(key[:, 0] * 100003 + key[:, 1], return_index=True)
        centre = (lo[:2] + hi[:2]) / 2
        eyes, dirs = [], []
        for i in first:
            t = Cl[i]
            out = t[:2] - centre
            n = np.linalg.norm(out)
            u = np.array([out[0] / n, out[1] / n, 0.0]) if n > 1e-6 else np.array([1.0, 0, 0])
            floor_t = np.array([t[0] + u[0] * 0.45, t[1] + u[1] * 0.45, 0.0])
            for back, up in ((1.7, 1.6), (2.1, 1.9), (1.4, 1.4), (2.5, 2.2)):
                e = floor_t + u * back + np.array([0, 0, up])
                aim = (floor_t + t) / 2                      # between floor patch and structure
                d = aim - e
                dist = np.linalg.norm(d)
                if dist < CAM_RANGE[0] or dist > CAM_RANGE[1]:
                    continue
                if self.clearance(e)[0] < self.dm:
                    continue
                dvec = d / dist
                # both the floor patch and the structure must be inside the frustum
                T = look_at(e, aim)
                ok = True
                for q in (floor_t, t):
                    vs = (q - e) @ T[:3, :3]
                    if not (CAM_RANGE[0] < vs[2] < CAM_RANGE[1]
                            and abs(np.arctan2(vs[0], vs[2])) < CAM_HALF_FOV[0]
                            and abs(np.arctan2(vs[1], vs[2])) < CAM_HALF_FOV[1]):
                        ok = False
                        break
                if not ok or not self.visible(e, t)[0]:
                    continue
                eyes.append(e); dirs.append(dvec)
                break
        return np.array(eyes).reshape(-1, 3), np.array(dirs).reshape(-1, 3)

    def orbit_views(self, lo, hi, standoff=2.5, n_az=12):
        """Fallback for small or barely sensed objects: rings of views around the
        detected cluster, looking at its centre, plus views from above."""
        lo, hi = np.asarray(lo, float) - 0.2, np.asarray(hi, float) + 0.2
        c = (lo + hi) / 2
        rxy = 0.5 * np.linalg.norm(hi[:2] - lo[:2])
        eyes, dirs = [], []
        heights = sorted({max(1.3, c[2] + 0.6), max(1.3, hi[2] + 1.6)})
        for z in heights:
            for a in np.linspace(0, 2 * np.pi, n_az, endpoint=False):
                for r in (rxy + standoff, rxy + standoff - 0.4, rxy + standoff + 0.6):
                    e = np.array([c[0] + r * np.cos(a), c[1] + r * np.sin(a), z])
                    if self.clearance(e)[0] >= self.dm:
                        eyes.append(e); dirs.append((c - e) / np.linalg.norm(c - e))
                        break
        # tie views: look down at the floor just outside the object's footprint,
        # so each frame holds the object's lower side AND floor fiducials
        # (absolute x, y and heading for small objects)
        for a in np.linspace(0, 2 * np.pi, n_az, endpoint=False) + np.pi / n_az:
            u = np.array([np.cos(a), np.sin(a), 0.0])
            # footprint edge in direction u (bounding box), target 0.3 m outside it
            tx = np.inf if abs(u[0]) < 1e-6 else (hi[0] - c[0]) / abs(u[0])
            ty = np.inf if abs(u[1]) < 1e-6 else (hi[1] - c[1]) / abs(u[1])
            edge = c[:2] + u[:2] * (min(tx, ty) + 0.3)
            tgt = np.array([edge[0], edge[1], 0.0])
            for out, up in ((2.0, 1.9), (2.4, 2.0), (1.6, 2.2)):
                e = tgt + u * out + np.array([0, 0, up])
                if self.clearance(e)[0] >= self.dm:
                    look = tgt - u * 0.5 + np.array([0, 0, 0.4])        # aim a little inward and up: object + floor
                    eyes.append(e); dirs.append((look - e) / np.linalg.norm(look - e))
                    break
        for dx, dy in ((0, 0), (0.6, 0), (-0.6, 0), (0, 0.6), (0, -0.6)):
            e = np.array([c[0] + dx * rxy, c[1] + dy * rxy, hi[2] + standoff])
            if self.clearance(e)[0] >= self.dm:
                eyes.append(e); dirs.append((c - e) / np.linalg.norm(c - e))
        return np.array(eyes).reshape(-1, 3), np.array(dirs).reshape(-1, 3)

    # ---------- coverage ----------
    def coverage_sets(self, eyes, dirs, C, N, tree):
        sets = []
        for e, d in zip(eyes, dirs):
            idx = np.array(tree.query_ball_point(e, CAM_RANGE[1]), int)
            if len(idx) == 0:
                sets.append(idx)
                continue
            T = look_at(e, e + d)
            v = C[idx] - e
            vs = v @ T[:3, :3]                    # into sensor frame
            z = vs[:, 2]
            ok = (z > CAM_RANGE[0]) & (np.linalg.norm(v, axis=1) < CAM_RANGE[1])
            ok &= np.abs(np.arctan2(vs[:, 0], z)) < CAM_HALF_FOV[0]
            ok &= np.abs(np.arctan2(vs[:, 1], z)) < CAM_HALF_FOV[1]
            u = v / np.linalg.norm(v, axis=1, keepdims=True)
            ok &= -np.einsum("ij,ij->i", u, N[idx]) > COS_INC
            idx = idx[ok]
            if len(idx):
                idx = idx[self.visible(np.repeat(e[None], len(idx), 0), C[idx])]
            sets.append(idx)
        return sets

    @staticmethod
    def greedy_cover(sets, n_items, already=None):
        covered = np.zeros(n_items, bool) if already is None else already.copy()
        chosen = []
        gains = np.array([len(s) for s in sets], float)
        heap = [(-g, i) for i, g in enumerate(gains) if g > 0]
        heapq.heapify(heap)
        while heap:
            g, i = heapq.heappop(heap)
            real = int((~covered[sets[i]]).sum())
            if real == 0:
                continue
            if heap and real < -heap[0][0]:
                heapq.heappush(heap, (-real, i))       # lazy re-evaluation
                continue
            chosen.append(i)
            covered[sets[i]] = True
        return chosen, covered

    # ---------- assignment and ordering ----------
    @staticmethod
    def sectors(points, k, centre):
        if len(points) == 0:
            return [np.array([], int) for _ in range(k)]
        ang = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
        order = np.argsort(ang)
        return [np.sort(x) for x in np.array_split(order, k)]

    @staticmethod
    def order_tour(P, start):
        n = len(P)
        if n == 0:
            return np.array([], int)
        left = list(range(n))
        cur = start
        tour = []
        while left:
            d = np.linalg.norm(P[left] - cur, axis=1)
            j = left.pop(int(np.argmin(d)))
            tour.append(j)
            cur = P[j]
        tour = np.array(tour)
        # 2-opt, bounded effort
        def length(t):
            Q = np.vstack([start, P[t]])
            return np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
        best = length(tour)
        for _ in range(3):
            improved = False
            for i in range(0, n - 2):
                for j in range(i + 2, min(n, i + 40)):
                    t2 = tour.copy()
                    t2[i:j] = t2[i:j][::-1]
                    l2 = length(t2)
                    if l2 < best - 1e-6:
                        tour, best, improved = t2, l2, True
            if not improved:
                break
        return tour

    def astar(self, a, b, margin, grid=0.5, planar_z=None, max_nodes=200000, min_z=None):
        """A* on a coarse lattice over cells with enough clearance."""
        res = self.occ.res
        f = max(1, int(round(grid / res)))
        C = self.clear[::f, ::f, ::f]
        lo = self.occ.lo
        def to_i(p):
            return tuple(np.clip(np.floor((p - lo) / (res * f)).astype(int), 0, np.array(C.shape) - 1))
        def to_p(i):
            return lo + (np.array(i) + 0.5) * res * f
        s, g = to_i(a), to_i(b)
        moves = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                 if (dx, dy, dz) != (0, 0, 0) and (planar_z is None or dz == 0)]
        openh = [(0.0, s)]
        gs = {s: 0.0}
        came = {}
        n = 0
        while openh and n < max_nodes:
            _, u = heapq.heappop(openh)
            n += 1
            if u == g:
                path = [b]
                while u in came:
                    u = came[u]
                    path.append(to_p(u) if planar_z is None else np.r_[to_p(u)[:2], planar_z])
                path[-1] = a
                return np.array(path[::-1])
            for m in moves:
                v = (u[0] + m[0], u[1] + m[1], u[2] + m[2])
                if not all(0 <= v[i] < C.shape[i] for i in range(3)):
                    continue
                if C[v] < margin and v != g:
                    continue
                if min_z is not None and v != g and to_p(v)[2] < min_z:
                    continue
                c = gs[u] + np.sqrt(m[0]**2 + m[1]**2 + m[2]**2)
                if c < gs.get(v, np.inf):
                    gs[v] = c
                    came[v] = u
                    h = np.sqrt(sum((v[i] - g[i])**2 for i in range(3)))
                    heapq.heappush(openh, (c + h, v))
        return None

    def link(self, waypoints, start, margin, planar_z=None, min_z=None):
        """Return the full path through waypoints, a flag per path point that
        marks scan views, and the indices of the waypoints that were reachable."""
        path = [start]
        is_view = [False]
        kept = []
        cur = start
        for wi, w in enumerate(waypoints):
            if self.segment_clear(cur, w, margin, min_z=min_z):
                seg = [w]
            else:
                p = self.astar(cur, w, margin, planar_z=planar_z, min_z=min_z)
                seg = list(p[1:]) if p is not None else None
            if seg is None:
                continue                       # unreachable view: skip it
            path.extend(seg)
            is_view.extend([False] * (len(seg) - 1) + [True])
            kept.append(wi)
            cur = w
        return np.array(path), np.array(is_view), np.array(kept, int)
