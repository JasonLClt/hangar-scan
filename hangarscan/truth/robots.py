"""TRUTH SIDE. True robot motion, odometry measurements, batteries, collisions.

The simulator knows each robot's true pose. The pipeline only receives
odometry increments with noise (IMU / visual-inertial for drones, wheel + IMU
for rovers) and raw sensor frames.
"""
import numpy as np

from ..geom import look_at, rotvec_to_R

# Astro Max: 4 motors on a ~0.92 m diagonal, 21" (0.53 m) props -> one sphere per prop disc,
# one for the body, two along the 0.63 m long scanner hanging 0.30 m below.
_m = 0.917 / 2 / np.sqrt(2)
DRONE_SPHERES = [(np.array([sx * _m, sy * _m, 0.0]), 0.30) for sx in (-1, 1) for sy in (-1, 1)] + \
                [(np.array([0.0, 0.0, 0.0]), 0.25),
                 (np.array([0.20, 0.0, -0.30]), 0.13), (np.array([-0.20, 0.0, -0.30]), 0.13)]
DRONE_RADIUS = 0.75     # bounding radius, used by the planner margin
ROVER_SPHERES = [(np.array([0.30, 0, 0.30]), 0.40), (np.array([-0.30, 0, 0.30]), 0.40)]   # Husky body (0.99 x 0.70 m)
MAST_NESTED = 1.0          # m, scanner head height with the mast retracted (driving)


def rover_mast_spheres(h):
    """Telescoping mast tube and the pan-tilt + scanner head at height h."""
    sph = [(np.array([0.0, 0, z]), 0.10) for z in np.arange(0.6, h - 0.2, 0.4)]
    return sph + [(np.array([0.0, 0, h]), 0.25)]
FLOOR_TILT_SIGMA = np.radians(0.03)   # local floor unevenness seen by a rover (truth only)


def yaw_pose(pos, yaw):
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T[:3, 3] = pos
    return T


class TrueRobot:
    def __init__(self, rid, kind, spec, start, rng):
        self.id, self.kind, self.rng = rid, kind, rng
        self.pos = np.asarray(start, float)
        self.yaw = 0.0
        self.t = 0.0
        self.spec = spec
        self.battery = 1.0
        self.trace = [(0.0, self.pos.copy(), 0.0)]
        if kind == "drone":
            # flight time vs payload: 39 min empty, 20 min at 3.0 kg (Freefly datasheet)
            m = spec["payload_kg"]
            minutes = 39 - (39 - 20) * m / 3.0
            self.drain_per_s = 1.0 / (minutes * 60)
            self.v_scan, self.v_move, self.acc = 3.0, 6.0, 2.5
        else:
            self.drain_per_s = 1.0 / (8 * 3600)
            self.v_scan, self.v_move, self.acc = 0.8, 1.5, 1.0

    def body_pose(self):
        T = yaw_pose(self.pos, self.yaw)
        if self.kind == "rover":
            # the floor is not perfectly flat: a small tilt that changes with position
            k = np.floor(self.pos[:2] / 2.0).astype(int)
            r = np.random.default_rng(abs(hash((int(k[0]), int(k[1])))) % (2**32))
            tilt = r.normal(size=2) * FLOOR_TILT_SIGMA
            from ..geom import rotvec_to_R
            T[:3, :3] = rotvec_to_R([tilt[0], tilt[1], 0.0]) @ T[:3, :3]
        return T

    def move_to(self, target, scanning, continuous=False):
        """Move in a straight line; return list of (t, pose) samples and the
        odometry measurement for the move.

        `continuous` marks a leg of a longer path: the robot flies through the
        waypoint instead of stopping at it, so no accelerate-decelerate cycle is
        charged. A path planned on a 0.5 m lattice would otherwise cost a full
        stop every half metre, which no real drone does."""
        target = np.asarray(target, float)
        d = target - self.pos
        L = float(np.linalg.norm(d))
        v = self.v_scan if scanning else self.v_move
        if L < 1e-6:
            return [], (np.zeros(3), 0.0)
        if scanning:
            # the scanner works in motion (rated to 40 m/s relative speed), so the
            # robot flies through scan views at constant speed; a small overhead
            # per view covers turning onto the next heading
            dur = L / v + 0.15
        elif continuous:
            dur = L / v                      # mid-path waypoint: no stop
        else:
            # trapezoid / triangle velocity profile for a leg that starts and ends at rest
            ta = v / self.acc
            dur = 2 * np.sqrt(L / self.acc) if L < v * ta else L / v + ta
        n = max(1, int(dur / 0.25))
        new_yaw = np.arctan2(d[1], d[0]) if np.linalg.norm(d[:2]) > 0.2 else self.yaw
        samples = []
        for k in range(1, n + 1):
            p = self.pos + d * (k / n)
            samples.append((self.t + dur * k / n, p))
        dyaw = (new_yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.pos = target.copy()
        self.yaw = new_yaw
        self.t += dur
        self.battery -= dur * self.drain_per_s
        self.trace.extend([(t, p, new_yaw) for t, p in samples])
        # odometry measurement with noise (expressed in world axes, small-angle)
        if self.kind == "drone":
            sig = 0.010 * L + 0.003
            yaw_sig = np.radians(0.05 + 0.03 * L)
        else:
            sig = 0.015 * L + 0.002
            yaw_sig = np.radians(0.05 + 0.05 * L)
        meas_d = d + self.rng.normal(size=3) * sig
        if self.kind == "rover":
            meas_d[2] = d[2] + self.rng.normal() * 0.002
        meas_yaw = dyaw + self.rng.normal() * yaw_sig
        return samples, (meas_d, meas_yaw)

    def wait(self, dt):
        self.t += dt
        self.battery -= dt * self.drain_per_s


def _spheres(kind, yaw, mast_h=MAST_NESTED):
    sph = DRONE_SPHERES if kind == "drone" else ROVER_SPHERES + rover_mast_spheres(mast_h)
    R = yaw_pose(np.zeros(3), yaw)[:3, :3]
    return np.array([R @ c for c, _ in sph]), np.array([r for _, r in sph])


def body_collision_batch(world, kind, positions, yaws, mast_h=MAST_NESTED):
    """Collision test for many body poses in one mesh query.
    Returns per pose (hit_object, hit_hangar, clearance_object, clearance_hangar)."""
    positions = np.atleast_2d(positions)
    out_c, out_r, owner = [], [], []
    for i, (p, y) in enumerate(zip(positions, np.broadcast_to(yaws, len(positions)))):
        c, r = _spheres(kind, y, mast_h)
        base = p.copy()
        if kind == "rover":
            base[2] = 0.0
        out_c.append(c + base)
        out_r.append(r)
        owner.append(np.full(len(r), i))
    C, Rr, own = np.concatenate(out_c), np.concatenate(out_r), np.concatenate(owner)
    cl = world.clearance(C)
    do, dh = cl["object"] - Rr, cl["hangar"] - Rr
    if kind == "rover":
        # wheels stand on the floor: ignore floor contact of the low body spheres
        dh = np.where(C[:, 2] - Rr < 0.05, np.inf, dh)
    res = []
    for i in range(len(positions)):
        m = own == i
        res.append((bool(np.any(do[m] < 0)), bool(np.any(dh[m] < 0)), float(do[m].min()), float(dh[m].min())))
    return res
