"""Executor: the only module that imports both sides.

It moves the TRUE robots, asks the TRUE sensors for measurements, and hands
the pipeline nothing but those measurements (sensor-frame points, noisy
odometry, commanded gimbal angles). It also runs the truth-side collision
checks and writes the run log.
"""
import json
import os
import time

import numpy as np
import yaml

from .geom import inv, look_at, perturb, rotvec_to_R
from .pipeline.core import Pipeline
from .pipeline.merge import finish
from .pipeline.adjust import adjust
from .pipeline.planner import Planner
from .pipeline.occupancy import FREE, OCC, UNKNOWN
from .truth.robots import DRONE_RADIUS, TrueRobot, body_collision_batch, yaw_pose
from .truth.sensors import LivoxSim, MotionCamSim
from .truth.world import TruthWorld
from .truth.fiducials import FloorTags

# Fixed lidars. Four hang inverted from the roof trusses at 12 m: their FOV runs
# from 52 deg below horizontal to 7 deg above, so they cover the floor and the
# sides of an object. Anything taller than their mount (a 787 fin reaches 17 m)
# is above that band, so two more sit upright on columns at 5 m on opposite
# corners, where the same FOV points upward and covers tall structure. All four
# corners are used so that coverage does not depend on where the object stands.
# Together they see 100% of the 787's surface above 10 m, against 78% without.
INV = rotvec_to_R([np.pi, 0, 0])
UP = np.eye(3)
# Third field: may this mount act as an absolute reference for the point cloud?
# Each mount self-calibrates by matching its own returns to the hangar STL. The
# inverted roof units see the floor and nearby walls and come out 1-2 mm from
# truth. The upright column units see only the roof and far walls - no structure
# within 15 m - and come out 9-12 mm out, which is a bias their own covariance
# cannot detect. They are excellent for search, mapping and view planning, where
# a centimetre is irrelevant, so they are used for those and not as an anchor.
ROOF_MOUNTS = [((sx * 18.0, sy * 16.0, 12.0), INV, True) for sx in (-1, 1) for sy in (-1, 1)] \
    + [((sx * 25.0, sy * 20.0, 5.0), UP, False) for sx in (-1, 1) for sy in (-1, 1)]
# docks checked against the hangar map: the +x,+y corner has a structure, so dock 3 sits at x = 26
DRONE_DOCKS = [(-37.0, -31.0, 0.6), (37.0, -31.0, 0.6), (26.0, 33.0, 0.6), (-37.0, 31.0, 0.6)]
ROVER_DOCKS = [(-38.0, 0.0, 0.0), (38.0, 0.0, 0.0)]
SCANNER_OFFSET = np.array([0.0, 0.0, -0.30])     # gimbal below the drone body
ROVER_MAST = np.array([0.0, 0.0, 2.50])          # pan-tilt head on a 2.5 m telescoping mast
INV_MOUNT = rotvec_to_R([np.pi, 0, 0])           # robot-mounted lidars hang inverted


ROVER_VIEWS_PER_PASS = 30


class Run:
    def __init__(self, hangar_stl, object_stl, out_ply, workdir, cfg_path="config/sensors.yaml",
                 seed=0, budget_s=900, log=None, out_voxel=0.004):
        self.t_wall = time.time()
        self.rng = np.random.default_rng(seed)
        self.logf = log or print
        self.out_ply, self.workdir, self.budget = out_ply, workdir, budget_s
        self.out_voxel = out_voxel
        os.makedirs(workdir, exist_ok=True)
        self.events, self.collisions = [], []
        self.audit_true = {}
        self.captures = []           # (t, robot, true scanner pose, n_tags) for the replay viewer
        self.tie_done = []           # tie-view positions already flown
        cfg = yaml.safe_load(open(cfg_path))
        self.models = cfg["models"]
        self.world = TruthWorld(hangar_stl, object_stl)                 # truth
        self.pipe = Pipeline(hangar_stl, workdir, log=self.log, rng=np.random.default_rng(seed + 1))
        # floor fiducials: true positions on the truth side, surveyed positions to the pipeline
        lo, hi = self.pipe.hangar.interior_lo, self.pipe.hangar.interior_hi
        self.tags = FloorTags(lo[:2], hi[:2], rng=np.random.default_rng(seed + 2))
        self.pipe.fiducials = self.tags.surveyed.copy()
        self.sim_t = 0.0

    def sim_now(self):
        rob = getattr(self, "robots", None)
        t0 = getattr(self, "sim_t", 0.0)
        return max([r["true"].t for r in rob.values()] + [t0]) if rob else t0

    def log(self, msg):
        self.logf(msg)
        self.events.append({"wall_s": round(time.time() - self.t_wall, 1),
                            "sim_t": round(self.sim_now(), 1), "msg": msg})

    # ------------------------------------------------------------------ phases
    def phase_search(self, seconds=3.0):
        """Fixed roof lidars integrate for a few seconds; mount poses refined vs hangar."""
        nominal_err = []
        for i, (m, R, can_anchor) in enumerate(ROOF_MOUNTS):
            self.pipe.roof_anchor_ok[f"roof_lidar_{i+1}"] = can_anchor
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = m
            # true mount differs from the installation drawing by a survey error
            T_true = perturb(T, self.rng.normal(size=3) * 0.02, self.rng.normal(size=3) * np.radians(0.3))
            lid = LivoxSim(self.models["livox_mid360"], self.rng)
            for _ in range(int(seconds * 10)):
                p, _ = lid.capture(self.world, T_true)
                self.pipe.add_roof_frame(f"roof_lidar_{i+1}", T, p)
            nominal_err.append(T_true)
        self.roof_true = nominal_err
        found = self.pipe.calibrate_and_search()
        # small objects give few returns: keep integrating, 3 s at a time, up to 60 s
        while not found and self.sim_t + seconds < 60.0:
            more = {}
            for i, Tt in enumerate(nominal_err):
                lid = LivoxSim(self.models["livox_mid360"], self.rng)
                more[f"roof_lidar_{i+1}"] = [lid.capture(self.world, Tt)[0] for _ in range(30)]
            self.sim_t += 3.0
            found = self.pipe.add_search_frames(more)
            if not found:
                self.log(f"[search] nothing yet after {self.sim_t + seconds:.0f} s, integrating more")
        for i, Tt in enumerate(nominal_err):
            Te = self.pipe.roof[f"roof_lidar_{i+1}"][0]
            self.log(f"[truth-audit] roof_lidar_{i+1} mount error after calibration: "
                     f"{np.linalg.norm(Te[:3,3]-Tt[:3,3])*1000:.1f} mm")
        self.sim_t += seconds
        return found

    def roof_continuous(self, seconds):
        """The roof lidars run for the whole mission. Their returns (sampled
        here as `seconds` worth of frames) densify the anchor surface."""
        lids = [LivoxSim(self.models["livox_mid360"], self.rng) for _ in self.roof_true]
        for i, (Tt, lid) in enumerate(zip(self.roof_true, lids)):
            for _ in range(int(seconds * 10)):
                p, _ = lid.capture(self.world, Tt)
                self.pipe.add_roof_object_frame(f"roof_lidar_{i+1}", p)

    def setup_robots(self):
        self.robots = {}
        ds = self.models["photoneo_motioncam3d_lplus"]
        for i, d in enumerate(DRONE_DOCKS):
            rid = f"drone_{i+1}"
            tr = TrueRobot(rid, "drone", {"payload_kg": 2.0}, d, self.rng)
            T_dock = yaw_pose(np.array(d), 0.0)
            self.pipe.add_robot(rid, "drone", perturb(T_dock, self.rng.normal(size=3) * 0.002, np.zeros(3)))
            self.robots[rid] = {"true": tr, "cam": MotionCamSim(ds, self.rng),
                                "lidar": LivoxSim(self.models["livox_mid360"], self.rng), "since_loc": 0.0}
        for i, d in enumerate(ROVER_DOCKS):
            rid = f"rover_{i+1}"
            tr = TrueRobot(rid, "rover", {}, d, self.rng)
            T_dock = yaw_pose(np.array(d), 0.0)
            self.pipe.add_robot(rid, "rover", perturb(T_dock, self.rng.normal(size=3) * 0.002 * [1, 1, 0], np.zeros(3)))
            self.robots[rid] = {"true": tr, "cam": MotionCamSim(ds, self.rng),
                                "lidar": LivoxSim(self.models["livox_mid360"], self.rng), "since_loc": 0.0}

    # ------------------------------------------------------------------ motion
    def _lidar_pose_true(self, rid):
        tr = self.robots[rid]["true"]
        T = tr.body_pose()
        if tr.kind == "drone":
            T = T.copy(); T[:3, :3] = T[:3, :3] @ INV_MOUNT
        else:
            T = T.copy(); T[:3, 3] = T[:3, 3] + [0, 0, 0.45]
        return T

    def _lidar_rel(self, kind):
        T = np.eye(4)
        if kind == "drone":
            T[:3, :3] = INV_MOUNT
        else:
            T[:3, 3] = [0, 0, 0.45]
        return T

    def move(self, rid, target, scanning, continuous=False):
        """Long moves are flown in <= 2 m steps with a lidar fix in between, as a
        robot localising continuously would. The sub-steps are a sensing detail,
        not stops: they are charged as continuous motion."""
        target = np.asarray(target, float)
        start = self.pipe.robots[rid].T[:3, 3].copy()
        L = float(np.linalg.norm(target - start))
        n = max(1, int(np.ceil(L / 2.0)))
        for k in range(1, n + 1):
            last = k == n
            self._move_step(rid, start + (target - start) * (k / n), scanning,
                            continuous=continuous or not last)
            if n > 1 and not last:
                self.localise(rid)

    def _move_step(self, rid, target, scanning, continuous=False):
        """The robot's controller drives its ESTIMATED position to the target,
        so the true position ends up off by the estimation error."""
        R = self.robots[rid]
        tr = R["true"]
        err = tr.pos - self.pipe.robots[rid].T[:3, 3]
        true_target = np.asarray(target, float) + err
        if tr.kind == "rover":
            true_target[2] = 0.0
        samples, (md, myaw) = tr.move_to(true_target, scanning, continuous=continuous)
        if samples:
            ts = [t for t, _ in samples]
            ps = np.array([p for _, p in samples])
            res = body_collision_batch(self.world, tr.kind, ps, tr.yaw)
        else:
            ts, ps, res = [], [], []
        for t, p, (ho, hh, do, dh) in zip(ts, ps, res):
            if ho or hh:
                self.collisions.append({"t": round(t, 2), "robot": rid, "with": "object" if ho else "hangar",
                                        "pos": np.round(p, 3).tolist(), "clearance_m": round(min(do, dh), 3)})
                self.log(f"[COLLISION] {rid} with {'object' if ho else 'hangar'} at t={t:.1f}s pos={np.round(p,2).tolist()} "
                         f"(commanded {np.round(target,2).tolist()}, est error {np.round(err,3).tolist()})")
        self.pipe.odometry(rid, md, myaw)
        R["since_loc"] += samples[-1][0] - (samples[0][0] - 0.25) if samples else 0.0
        if R["since_loc"] >= 1.0:
            self.localise(rid)

    def localise(self, rid, integrate=True):
        R = self.robots[rid]
        p, _ = R["lidar"].capture(self.world, self._lidar_pose_true(rid))
        # the pipeline knows the lidar mount on the body (extrinsic calibration)
        rel = self._lidar_rel(R["true"].kind)
        est = self.pipe.robots[rid]
        est.T = est.T @ rel
        self.pipe.robot_lidar(rid, p, integrate=integrate)
        est.T = est.T @ inv(rel)
        R["since_loc"] = 0.0

    def floor_fix(self, rid):
        """Rover only: point the scanner down at the floor beside the robot and
        read the surveyed fiducials, fixing x, y and heading absolutely."""
        R = self.robots[rid]
        tr = R["true"]
        h = 1.4
        T_rel = np.eye(4)
        aim = np.array([1.5, 0.0, -h])          # 1.5 m ahead, on the floor
        T_rel[:3, :3] = self.pipe.robots[rid].T[:3, :3].T @ look_at(np.zeros(3), aim)[:3, :3]
        T_rel[:3, 3] = [0, 0, h]
        T_true = tr.body_pose() @ perturb(T_rel, np.zeros(3), self.rng.normal(size=3) * np.radians(0.02))
        tags = self.tags.detect(self.world, T_true, np.radians([52.8 / 2, 39.1 / 2]), max_incidence_deg=80.0)
        n = self.pipe.fiducial_fix(rid, T_rel, tags)
        tr.wait(1.2)                             # pan-tilt down, capture, back up
        if n:
            self.n_floor_fix = getattr(self, "n_floor_fix", 0) + 1
        return n

    def capture(self, rid, view_dir, mast_h=None, fixed=False):
        """Point the gimbal along view_dir (world) using the ESTIMATED body pose,
        then take one scanner frame."""
        R = self.robots[rid]
        tr, est = R["true"], self.pipe.robots[rid]
        if tr.kind == "drone":
            off = SCANNER_OFFSET
        else:
            # extend the mast to the view height, check the extended mast, scan, retract
            h = float(mast_h if mast_h is not None else ROVER_MAST[2])
            off = np.array([0.0, 0.0, h])
            ho, hh, do, dh = body_collision_batch(self.world, "rover", tr.pos[None], tr.yaw, mast_h=h)[0]
            if ho or hh:
                self.collisions.append({"t": round(tr.t, 2), "robot": rid, "with": "object" if ho else "hangar",
                                        "pos": np.round(tr.pos, 3).tolist(), "clearance_m": round(min(do, dh), 3),
                                        "note": f"mast extended to {h:.2f} m"})
                self.log(f"[COLLISION] {rid} mast at {h:.2f} m with {'object' if ho else 'hangar'}")
            tr.wait(1.5 * abs(h - 1.0) / 1.0 + 0.5)     # mast travel ~1 m/s up and down, plus settling
        T_est_body = est.T
        R_view = look_at(np.zeros(3), view_dir)[:3, :3]
        T_rel = np.eye(4)
        T_rel[:3, :3] = T_est_body[:3, :3].T @ R_view
        T_rel[:3, 3] = off
        # true scanner pose: true body * commanded gimbal * small encoder error
        T_true = tr.body_pose() @ perturb(T_rel, np.zeros(3), self.rng.normal(size=3) * np.radians(0.02))
        pts, _ = R["cam"].capture(self.world, T_true)
        tags = self.tags.detect(self.world, T_true, np.radians([52.8 / 2, 39.1 / 2]), max_incidence_deg=75.0)
        # a frame shot from a station just fixed on surveyed fiducials is absolute
        prior = (0.0015, np.radians(0.05)) if fixed else None
        f = self.pipe.scanner_frame(rid, T_rel, pts, tags=tags, prior=prior)
        if f is not None:
            # truth audit only: kept in the executor, never given to the pipeline
            self.audit_true[f["id"]] = T_true
            self.captures.append((round(tr.t, 2), rid, T_true[:3, :4].round(4).tolist(), len(tags)))
        return f

    # ------------------------------------------------------------------ plans
    def execute_path(self, rid, path, views, dirs, mast=None, guard=None):
        k = 0
        n = len(path) - 1
        drone = self.robots[rid]["true"].kind == "drone"
        for j, (p, is_view) in enumerate(zip(path[1:], views[1:]), start=1):
            # Independent check, before each leg is flown: how close does the leg
            # come to anything in the map as it stands now? Legs inside the drone's
            # 0.75 m bounding radius + 0.1 m are logged (with the numbers) as near
            # misses; the truth-side collision detector records any actual contact.
            if guard is not None and drone:
                cur = self.pipe.robots[rid].T[:3, 3]
                if not guard.segment_clear(cur, p, DRONE_RADIUS + 0.1):
                    n = max(2, int(np.linalg.norm(p - cur) / 0.2) + 1)
                    P = cur + (p - cur) * np.linspace(0, 1, n)[:, None]
                    c = guard.clearance(P)
                    self.safety_skips += 1
                    if self.safety_skips <= 8:
                        self.log(f"[safety] near miss {rid}: leg {np.round(cur,2).tolist()} -> "
                                 f"{np.round(p,2).tolist()} (view={bool(is_view)}), map clearance "
                                 f"min {c.min():.2f} m at {np.round(P[c.argmin()],2).tolist()}, "
                                 f"ends {c[0]:.2f}/{c[-1]:.2f} m")
            # a waypoint that is not a scan view and not the end of the path is
            # flown through, so only genuine stops cost an acceleration cycle
            self.move(rid, p, scanning=is_view, continuous=not is_view and j < n)
            if is_view:
                fixed = False
                if self.robots[rid]["true"].kind == "rover":
                    fixed = self.floor_fix(rid) > 0   # absolute x, y, heading before each scan
                self.capture(rid, dirs[k], None if mast is None else mast[k], fixed=fixed)
                k += 1
            tr = self.robots[rid]["true"]
            if tr.battery < 0.25:
                self.log(f"[battery] {rid} at {tr.battery*100:.0f}%: returning to dock")
                break

    def rover_explore(self, rid, budget_s):
        """Frontier exploration at rover height: drive toward the nearest frontier
        (free cell next to unknown) inside the object's footprint, sensing as it goes."""
        tr = self.robots[rid]["true"]
        t_end = tr.t + budget_s
        pipe = self.pipe
        lo = pipe.obj_lo - 3.0
        hi = pipe.obj_hi + 3.0
        visited = []
        why = "time"
        while tr.t < t_end:
            self.localise(rid)
            occ = pipe.occ
            z0, z1 = occ.idx(np.array([0, 0, 0.35]))[2], occ.idx(np.array([0, 0, 1.3]))[2]
            slab = occ.state[:, :, z0:z1 + 1]
            free2d = np.all(slab == FREE, axis=2)
            unk2d = np.any(slab == UNKNOWN, axis=2)
            from scipy.ndimage import binary_dilation, distance_transform_edt
            frontier = free2d & binary_dilation(unk2d)
            if not frontier.any():
                why = "no frontier"; break
            # approach points: free cells with room for the rover, within 2.5 m of a frontier
            near_front = distance_transform_edt(~frontier) * occ.res <= 2.5
            planner = Planner(occ)
            clear2d = planner.clear[:, :, occ.idx(np.array([0, 0, 0.6]))[2]]
            cand = free2d & near_front & (clear2d >= 0.95)
            ij = np.argwhere(cand)
            if len(ij) == 0:
                why = f"no approach cell ({frontier.sum()} frontier cells)"; break
            xy = occ.lo[:2] + (ij + 0.5) * occ.res
            inb = np.all((xy > lo[:2]) & (xy < hi[:2]), axis=1)
            xy = xy[inb]
            if len(xy) == 0:
                why = f"no approach cell near object ({len(ij)} elsewhere)"
                if os.environ.get("HS_DEBUG"):
                    np.savez("/tmp/explore_dbg.npz", free2d=free2d, unk2d=unk2d, frontier=frontier,
                             clear2d=clear2d, lo=occ.lo, res=occ.res, olo=lo, ohi=hi)
                break
            est = pipe.robots[rid].T[:3, 3]
            d = np.linalg.norm(xy - est[:2], axis=1)
            d[d < 1.0] = np.inf
            for v in visited:
                d[np.linalg.norm(xy - v, axis=1) < 3.0] = np.inf
            j = int(np.argmin(d))
            if not np.isfinite(d[j]):
                why = "all goals visited"; break
            goal = np.r_[xy[j], 0.0]
            visited.append(xy[j])
            path = planner.astar(np.r_[est[:2], 0.6], np.r_[goal[:2], 0.6], margin=0.75, planar_z=0.6)
            if path is None:
                continue
            for p in path[1:6]:                  # drive a few cells, then re-sense
                self.move(rid, np.r_[p[:2], 0.0], scanning=False)
        self.log(f"[explore] {rid} done at t={tr.t:.0f}s, {len(visited)} frontier goals ({why})")

    def rover_probe(self, rids, budget_s):
        """Underside probe. The roof lidars look down, so they never see a
        downward-facing surface (a wing or slab underside, a fuselage belly);
        those surfaces are missing from the map, and a planner can only aim at
        what is in the map. The rovers' upright lidars do see them. So the rovers
        drive a loop of goals under every overhang (object above 1.3 m with free
        space below) and around the object's outline, sensing at each goal; the
        undersides then appear as surfels and get rover views in the next pass."""
        pipe, occ = self.pipe, self.pipe.occ
        planner = Planner(occ)
        iz = occ.idx(np.array([0, 0, 0.6]))[2]
        z0, z1 = occ.idx(np.array([0, 0, 0.35]))[2], occ.idx(np.array([0, 0, 1.3]))[2]
        hi_z = occ.idx(np.array([0, 0, 1.3]))[2]
        occ_above = np.any(occ.state[:, :, hi_z + 1:] == OCC, axis=2)
        lo, hi = pipe.obj_lo - 3.0, pipe.obj_hi + 3.0
        i0 = np.clip(occ.idx(np.r_[lo[:2], 0])[:2], 0, None)
        i1 = np.minimum(occ.idx(np.r_[hi[:2], 0])[:2], np.array(occ.shape[:2]) - 1)
        box = np.zeros(occ.shape[:2], bool); box[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] = True
        free_low = np.all(occ.state[:, :, z0:z1 + 1] == FREE, axis=2)
        roomy = planner.clear[:, :, iz] >= planner.rm + 0.2
        from scipy.ndimage import binary_dilation
        under = box & occ_above & free_low & roomy
        foot = box & occ_above
        ring = binary_dilation(foot, iterations=int(2.0 / occ.res)) & ~binary_dilation(foot, iterations=int(1.0 / occ.res))
        ring &= box & free_low & roomy
        pts = []
        for m, sp in ((under, 3.0), (ring, 5.0)):
            xy = occ.lo[:2] + (np.argwhere(m) + 0.5) * occ.res
            # thin to one goal per `sp` metres
            keep = []
            for q in xy[np.random.default_rng(0).permutation(len(xy))]:
                if all(np.linalg.norm(q - k) >= sp for k in keep):
                    keep.append(q)
            pts += keep
        if not pts:
            self.log("[probe] no overhang or outline goals")
            return
        pts = np.array(pts)
        self.log(f"[probe] {int(under.sum())} overhang cells; {len(pts)} goals for {len(rids)} rovers")
        centre = (pipe.obj_lo + pipe.obj_hi) / 2
        for rid, idx in zip(rids, planner.sectors(np.c_[pts, np.zeros(len(pts))], len(rids), centre)):
            tr = self.robots[rid]["true"]
            t_end = tr.t + budget_s
            est = pipe.robots[rid].T[:3, 3]
            g = pts[idx]
            order = planner.order_tour(np.c_[g, np.zeros(len(g))], np.r_[est[:2], 0.0])
            n_done = 0
            for q in g[order]:
                if tr.t > t_end:
                    break
                est = pipe.robots[rid].T[:3, 3]
                path = planner.astar(np.r_[est[:2], 0.6], np.r_[q, 0.6], margin=0.75, planar_z=0.6)
                if path is None:
                    continue
                for k, p in enumerate(path[1:]):
                    self.move(rid, np.r_[p[:2], 0.0], scanning=False, continuous=k < len(path) - 2)
                self.localise(rid)
                n_done += 1
            self.log(f"[probe] {rid}: {n_done} goals sensed, t={tr.t:.0f}s")

    def plan_pass(self, label, drones, rovers, skip_covered):
        C, N = self.pipe.surfels()
        if len(C) == 0:
            C, N = np.zeros((0, 3)), np.zeros((0, 3))
        covered = self.pipe.dense_covered(C, N) if (skip_covered and len(C)) else np.zeros(len(C), bool)
        planner = Planner(self.pipe.occ)
        from scipy.spatial import cKDTree
        tree = cKDTree(C)
        plans = {}
        # rovers first, on undersides: a rover frame is fixed on surveyed floor
        # fiducials (about 1.7 mm), a drone frame only by lidar and overlap. Rovers
        # cover what they can reach; drones take everything else.
        cov_r = covered.copy()
        rover_sel = None
        if rovers and skip_covered:
            er, dr, _ = planner.rover_candidates(C, N)
            if len(er):
                Sr = planner.coverage_sets(er, dr, C, N, tree)
                chr_, _ = planner.greedy_cover(Sr, len(C), already=covered)
                # Rovers drive at 0.8 m/s and raise a mast at each view, so a pass
                # with hundreds of rover views would outlast the drones by many
                # minutes. They take the best (highest-gain) underside views, up to
                # ROVER_VIEWS_PER_PASS each; the drones pick up whatever is left.
                chr_ = list(chr_)[:ROVER_VIEWS_PER_PASS * len(rovers)]
                cov_r = covered.copy()
                for c_ in chr_:
                    cov_r[list(Sr[c_])] = True
                rover_sel = (er[chr_], dr[chr_])
            self.log(f"[plan] {label}: {int((N[:, 2] < -0.25).sum())} downward surfels, "
                     f"{len(er)} rover candidates")
        # drones
        e, d, _ = planner.drone_candidates(C, N)
        S = planner.coverage_sets(e, d, C, N, tree)
        ch, cov_d = planner.greedy_cover(S, len(C), already=cov_r)
        ev, dv = e[ch], d[ch]
        # small or thinly sensed object: add an orbit of views around it (first pass only)
        ext = self.pipe.obj_hi - self.pipe.obj_lo
        if not skip_covered and (len(C) < 150 or np.max(ext) < 6.0):
            eo, do_ = planner.orbit_views(self.pipe.obj_lo, self.pipe.obj_hi)
            ev, dv = np.vstack([ev, eo]), np.vstack([dv, do_])
            self.log(f"[plan] small object: added {len(eo)} orbit views")
        # Tie views: frames holding object surface and floor fiducials together.
        # Planned on every pass, because low structure (gear, nacelle bottoms,
        # flaps) is often invisible to the roof lidars and only appears in the
        # map once the rovers and drones have been under and beside the object.
        # Views already flown are skipped.
        et, dt = planner.tie_views(C, N, self.pipe.obj_lo, self.pipe.obj_hi)
        if len(et) and self.tie_done:
            from scipy.spatial import cKDTree as _kd
            keep = _kd(np.array(self.tie_done)).query(et, k=1)[0] > 2.0
            et, dt = et[keep], dt[keep]
        if len(et):
            self.tie_done.extend(et.tolist())
            ev, dv = np.vstack([ev, et]), np.vstack([dv, dt])
            self.log(f"[plan] {label}: added {len(et)} tie views (object + floor fiducials)")
        centre = (self.pipe.obj_lo + self.pipe.obj_hi) / 2
        for rid, idx in zip(drones, planner.sectors(ev, len(drones), centre)):
            start = self.pipe.robots[rid].T[:3, 3]
            order = planner.order_tour(ev[idx], start)
            # the drone body flies above the scanner (gimbal offset)
            # drones never fly below 1.4 m (the floor is not in the occupancy map)
            path, isv, kept = planner.link(ev[idx][order] - SCANNER_OFFSET, start, planner.dm, min_z=1.4)
            plans[rid] = (path, isv, dv[idx][order][kept])
        n_drone = len(ch)
        # rovers (undersides)
        n_rover = 0
        if rover_sel is not None and len(rover_sel[0]):
            evr, dvr = rover_sel
            n_rover = len(evr)
            for rid, idx in zip(rovers, planner.sectors(evr, len(rovers), centre)):
                start = self.pipe.robots[rid].T[:3, 3].copy()
                start[2] = 0.0
                pts = evr[idx].copy(); pts[:, 2] = 0.0
                order = planner.order_tour(pts, start)
                path, isv, kept = planner.link(np.c_[pts[order][:, :2], np.full(len(order), 0.6)],
                                               np.r_[start[:2], 0.6], planner.rm, planar_z=0.6)
                path[:, 2] = 0.0
                plans[rid] = (path, isv, dvr[idx][order][kept], evr[idx][order][kept][:, 2])
        self.log(f"[plan] {label}: {len(C)} surfels, {covered.sum()} already scanned, "
                 f"{len(ev)} drone views, {n_rover} rover views")
        return plans

    def run_plans(self, plans):
        # each robot runs its own plan; the slowest sets the pass duration
        t0 = {rid: self.robots[rid]["true"].t for rid in plans}
        guard = Planner(self.pipe.occ)
        for rid, plan in plans.items():
            # views can be skipped by link(); keep directions aligned to kept views
            path, isv, vd = plan[:3]
            self.execute_path(rid, path, isv, vd, plan[3] if len(plan) > 3 else None, guard=guard)
        if self.safety_skips:
            self.log(f"[safety] {self.safety_skips} near-miss legs so far (map clearance under 0.85 m)")
        dur = max([self.robots[r]["true"].t - t0[r] for r in plans] + [0])
        return dur

    def return_home(self):
        for i, rid in enumerate(self.robots):
            pass   # docking flights are not counted in the scan time

    # ------------------------------------------------------------------ main
    def run(self):
        self.log("[run] start")
        self.safety_skips = 0
        if not self.phase_search():
            return None
        self.setup_robots()
        for rid in self.robots:
            self.robots[rid]["true"].t = self.sim_t
        drones = [r for r in self.robots if r.startswith("drone")]
        rovers = [r for r in self.robots if r.startswith("rover")]
        # A dock the object stands on or next to is not safe to leave: check the
        # take-off column against the map and keep that drone grounded (logged).
        pl0 = Planner(self.pipe.occ)
        for rid in list(drones):
            p0 = self.pipe.robots[rid].T[:3, 3]
            col = np.array([p0 + [0, 0, dz] for dz in np.arange(0.8, 2.61, 0.2)])
            if np.min(pl0.clearance(col)) < pl0.dm:
                self.log(f"[safety] {rid}: take-off column blocked by the object "
                         f"(clearance {np.min(pl0.clearance(col)):.2f} m), drone stays docked")
                drones.remove(rid)
                del self.robots[rid]
                self.pipe.robots.pop(rid, None)
        # take-off: drones climb 2 m and localise
        for rid in drones:
            p = self.robots[rid]["true"].pos + [0, 0, 2.0]
            self.move(rid, p, scanning=False)
            self.localise(rid)
        # pass 1: drones scan what the roof saw, rovers explore underneath
        plans = self.plan_pass("pass 1", drones, [], skip_covered=False)
        self.run_plans(plans)
        for rid in rovers:
            self.rover_explore(rid, budget_s=120)
        self.rover_probe(rovers, budget_s=180)
        # Later passes chase whatever is sensed but not yet scanned. They keep
        # going while the time budget allows and each pass is still finding a
        # worthwhile number of new views, since coverage is the largest single
        # item in the score and the budget is rarely the binding constraint.
        for k in range(2, 8):
            t_now = max(r["true"].t for r in self.robots.values())
            if t_now > 0.75 * self.budget:
                self.log(f"[run] time budget reached at t={t_now:.0f}s, stopping after pass {k-1}")
                break
            plans = self.plan_pass(f"pass {k}", drones, rovers, skip_covered=True)
            n_views = sum(int(np.asarray(pl[1]).sum()) for pl in plans.values())
            # stop when a pass adds only a handful of views; a fixed threshold of
            # tens of views ended small objects (masts, parts) after one pass
            if n_views < 4:
                self.log(f"[run] pass {k} found only {n_views} new views: scanning is complete")
                break
            self.run_plans(plans)
        t_scan = max(r["true"].t for r in self.robots.values())
        self.log(f"[run] scanning finished at sim t = {t_scan:.0f} s ({t_scan/60:.1f} min)")
        self.roof_continuous(seconds=30.0)
        self.pipe.build_anchor()
        poses, astats = adjust(self.pipe, log=self.log)
        import pickle
        pickle.dump({"frames": self.pipe.frames, "poses": poses, "consistency_mm": astats.get("consistency_mm"),
                     "true": self.audit_true}, open(os.path.join(self.workdir, "frames_meta.pkl"), "wb"))
        self.pose_audit = {"registered": self._pose_err([f["T"] for f in self.pipe.frames]),
                           "adjusted": self._pose_err(poses),
                           "odometry_only": self._pose_err([f["T_est"] for f in self.pipe.frames])}
        for k, v in self.pose_audit.items():
            self.log(f"[truth-audit] frame pose error, {k}: median {v['pos_mm_median']} mm, "
                     f"p90 {v['pos_mm_p90']} mm, rot median {v['rot_deg_median']} deg")
        cons = np.array([np.nan if c is None else c for c in astats.get("consistency_mm", [])], float) / 1000
        from .pipeline.adjust import CONSISTENCY_MAX
        suspect = np.nan_to_num(cons, nan=0.0) > CONSISTENCY_MAX if len(cons) else None
        stats = finish(self.pipe, self.out_ply, self.out_voxel, log=self.log, poses=poses, suspect=suspect)
        stats["adjust"] = astats
        self.write_log(t_scan, stats)
        return t_scan

    def resume(self):
        """Stitch and merge the frames of a run that was cut short.

        The mission is not repeated: the frame point files and the journal of
        estimated poses are on disk, so only the search (which rebuilds the
        anchor surface) and the global adjustment are run again.
        """
        n = self.pipe.load_journal()
        self.log(f"[resume] {n} journalled frames recovered from {self.workdir}")
        self.phase_search()
        self.roof_continuous(seconds=30.0)
        self.pipe.build_anchor()
        poses, astats = adjust(self.pipe, log=self.log)
        import pickle
        pickle.dump({"frames": self.pipe.frames, "poses": poses,
                     "consistency_mm": astats.get("consistency_mm")},
                    open(os.path.join(self.workdir, "frames_meta.pkl"), "wb"))
        cons = np.array([np.nan if c is None else c for c in astats.get("consistency_mm", [])], float) / 1000
        from .pipeline.adjust import CONSISTENCY_MAX
        suspect = np.nan_to_num(cons, nan=0.0) > CONSISTENCY_MAX if len(cons) else None
        stats = finish(self.pipe, self.out_ply, self.out_voxel, log=self.log, poses=poses, suspect=suspect)
        self.log(f"[resume] wrote {self.out_ply}")
        return stats

    def _pose_err(self, poses):
        """Truth audit: error of the scanner pose at the frame centre (diagnostic only)."""
        e_p, e_r = [], []
        for f, T in zip(self.pipe.frames, poses):
            Tt = self.audit_true.get(f["id"])
            if Tt is None:
                continue
            c_s = inv(T) @ np.r_[f["centre"], 1.0]          # frame centre in the sensor frame
            e_p.append(np.linalg.norm((T @ c_s)[:3] - (Tt @ c_s)[:3]) * 1000)
            dR = T[:3, :3] @ Tt[:3, :3].T
            e_r.append(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        e_p, e_r = np.array(e_p), np.array(e_r)
        return {"pos_mm_median": round(float(np.median(e_p)), 2), "pos_mm_p90": round(float(np.percentile(e_p, 90)), 2),
                "rot_deg_median": round(float(np.median(e_r)), 3)}

    def write_log(self, t_scan, stats):
        frames = self.pipe.frames
        # truth audit of estimated poses (diagnostics only, never fed back)
        log = {
            "time_to_full_scan_s": round(t_scan, 1),
            "frames": len(frames),
            "collisions": self.collisions,
            "batteries": {rid: round(r["true"].battery * 100, 1) for rid, r in self.robots.items()},
            "localisation": {rid: {"updates": e.n_loc, "rejected": e.loc_fail,
                                   "fiducial_fixes": getattr(e, "n_fiducial_fix", 0)}
                             for rid, e in self.pipe.robots.items()},
            "output": stats,
            "truth_audit_pose_error": getattr(self, "pose_audit", None),
            "events": self.events,
            "traces": {rid: [[round(t, 2)] + np.round(p, 3).tolist() + [round(y, 3)] for t, p, y in r["true"].trace[::2]]
                       for rid, r in self.robots.items()},
            "captures": self.captures,
            "roof_lidars": [T[:3, :4].round(4).tolist() for T in self.roof_true],
            "robot_kinds": {rid: r["true"].kind for rid, r in self.robots.items()},
            "tags_surveyed_xy": np.round(self.tags.surveyed[:, :2], 3).ravel().tolist(),
        }
        with open(os.path.join(self.workdir, "run_log.json"), "w") as f:
            json.dump(log, f)
