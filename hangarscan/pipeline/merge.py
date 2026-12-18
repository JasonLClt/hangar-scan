"""Merge registered scanner frames into one point cloud and write the PLY.

Frames are transformed with their registered poses, hangar and floor returns
are removed with the hangar map, and points are spilled to spatial tiles on
disk so that each tile can be voxel-averaged in memory. Averaging the points
that fall in one voxel lowers the random noise of the output.
"""
import os
import shutil
import time

import numpy as np

from ..geom import transform

TILE = 2.0          # m; small tiles keep the per-tile voxel step in memory


def _tile_key(p):
    q = np.floor(p / TILE).astype(np.int64)
    return (q[:, 0] + 512) * 1_000_000 + (q[:, 1] + 512) * 1000 + (q[:, 2] + 512)


def _header(n):
    return ("ply\nformat binary_little_endian 1.0\n"
            "comment Hangar Scan Challenge - stitched scanner point cloud, world frame, metres\n"
            f"element vertex {n:012d}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar sensor\nend_header\n").encode()


def write_ply(path, pts, tags):
    n = len(pts)
    header = ("ply\nformat binary_little_endian 1.0\n"
              "comment Hangar Scan Challenge - stitched scanner point cloud, world frame, metres\n"
              f"element vertex {n}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar sensor\nend_header\n").encode()
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("s", "u1")])
    rec["x"], rec["y"], rec["z"], rec["s"] = pts[:, 0], pts[:, 1], pts[:, 2], tags
    with open(path, "wb") as f:
        f.write(header)
        rec.tofile(f)


def _key2(P, size=0.02):
    q = np.floor(P / size).astype(np.int64)
    return (q[:, 0] << 42) ^ (q[:, 1] << 21) ^ (q[:, 2] & 0x1FFFFF)


def finish(pipe, out_ply, voxel=0.004, log=print, poses=None, suspect=None):
    """suspect: per-frame flags from the adjustment. Points of a suspect frame
    are kept only where no consistent frame already covers the surface (2 cm
    cells), so a misaligned frame cannot lay a second skin over good data but
    still contributes surface that nothing else saw."""
    t0 = time.time()
    tiledir = os.path.join(pipe.workdir, "tiles")
    shutil.rmtree(tiledir, ignore_errors=True)
    os.makedirs(tiledir)
    sensor_tag = {}
    n_in = 0
    n_dropped = 0
    suspect = np.zeros(len(pipe.frames), bool) if suspect is None else np.asarray(suspect, bool)
    frame_order = [f for f in pipe.frames if not suspect[f["id"]]] + [f for f in pipe.frames if suspect[f["id"]]]
    good_keys = []
    good_set = None
    for f in frame_order:
        T = f["T"] if poses is None else poses[f["id"]]
        P = transform(T, np.load(f["file"]).astype(np.float64))
        # floor: scanner noise grows to ~3 mm at far range, so points within 10 mm of the floor plane are floor
        keep = ~pipe.hangar.is_structure(P) & (P[:, 2] > 0.010)
        P = P[keep]
        if len(P) == 0:
            continue
        if not suspect[f["id"]]:
            good_keys.append(np.unique(_key2(P[::4])))
        else:
            if good_set is None:
                good_set = np.unique(np.concatenate(good_keys)) if good_keys else np.zeros(0, np.int64)
            dup = np.isin(_key2(P), good_set)
            n_dropped += int(dup.sum())
            P = P[~dup]
            if len(P) == 0:
                continue
        n_in += len(P)
        tag = sensor_tag.setdefault(f["rid"], len(sensor_tag) + 1)
        keys = _tile_key(P)
        order = np.argsort(keys)
        keys, P = keys[order], P[order]
        starts = np.r_[0, np.nonzero(np.diff(keys))[0] + 1]
        ends = np.r_[starts[1:], len(keys)]
        for s, e in zip(starts, ends):
            with open(os.path.join(tiledir, f"{keys[s]}.bin"), "ab") as fh:
                rec = np.empty(e - s, dtype=[("p", "<f4", 3), ("t", "u1")])
                rec["p"], rec["t"] = P[s:e], tag
                rec.tofile(fh)
    # stream voxel-averaged tiles straight into the PLY (the output can exceed 100M points)
    rec_t = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("s", "u1")])
    n_out = 0
    with open(out_ply, "wb") as fo:
        hdr = _header(0)
        fo.write(hdr)
        for name in sorted(os.listdir(tiledir)):
            rec = np.fromfile(os.path.join(tiledir, name), dtype=[("p", "<f4", 3), ("t", "u1")])
            P = rec["p"]
            q = np.floor(P / np.float32(voxel)).astype(np.int64)
            key = (q[:, 0] << 42) ^ (q[:, 1] << 21) ^ (q[:, 2] & 0x1FFFFF)
            del q
            u, inv_idx, cnt = np.unique(key, return_inverse=True, return_counts=True)
            del key
            out = np.empty(len(u), rec_t)
            for k, c in enumerate("xyz"):
                out[c] = np.bincount(inv_idx, weights=P[:, k].astype(np.float64), minlength=len(u)) / cnt
            tag = np.zeros(len(u), np.uint8)
            tag[inv_idx] = rec["t"]
            out["s"] = tag
            out.tofile(fo)
            n_out += len(u)
            del rec, P, u, inv_idx, cnt, out, tag
        fo.seek(0)
        fo.write(_header(n_out))         # same length: the count field is zero-padded
    shutil.rmtree(tiledir, ignore_errors=True)
    pts = None
    stats = {"raw_points": int(n_in), "output_points": int(n_out), "voxel_m": voxel,
             "suspect_frames": int(suspect.sum()), "suspect_points_dropped": n_dropped,
             "sensor_tags": {v: k for k, v in sensor_tag.items()},
             "merge_s": round(time.time() - t0, 1)}
    log(f"[merge] {n_in} raw points -> {n_out} output points ({voxel*1000:.1f} mm voxels), "
        f"{stats['merge_s']} s")
    return stats
