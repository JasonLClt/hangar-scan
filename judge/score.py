"""Judge-side scoring tool (TRUTH SIDE - never imported by the pipeline).

Scores a PLY point cloud against the ground-truth object STL using the
challenge rules:
  - points more than 100 mm from the surface are discarded
  - RMS point error is computed over the remaining points
  - a surface point is covered if a cloud point lies within 3 mm of it
  - coverage is also reported at 10 mm and 100 mm (the leaderboard metric)

Works on clouds of 100M+ points: the PLY is memory-mapped and streamed in
chunks of 5M points. The RMS uses exact point-to-mesh distances on a random
sample of points (default 2 million).

Usage: python judge/score.py object.stl cloud.ply [--samples 2000000]
"""
import argparse
import json
import sys

import numpy as np
import point_cloud_utils as pcu
import trimesh
from scipy.spatial import cKDTree

TILE = 2.0


def _kd(p):
    return cKDTree(p, balanced_tree=False, compact_nodes=False)


def read_ply_xyz(path):
    """Memory-map a binary little-endian PLY vertex block (x, y, z float + extras)."""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
    lines = head.decode().splitlines()
    n = 0
    props = []
    in_vertex = False
    for ln in lines:
        p = ln.split()
        if p[:2] == ["element", "vertex"]:
            n, in_vertex = int(p[2]), True
        elif p and p[0] == "element":
            in_vertex = False
        elif p and p[0] == "property" and in_vertex:
            props.append((p[2], {"float": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
                                 "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}[p[1]]))
    dt = np.dtype(props)
    mm = np.memmap(path, dtype=dt, mode="r", offset=len(head), shape=(n,))
    return mm


def score(stl_path, ply_path, n_samples=2_000_000, n_rms=2_000_000, seed=0, save_misses=None):
    mesh = trimesh.load(stl_path, force="mesh")
    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.faces, np.int32)
    v = read_ply_xyz(ply_path)
    n = len(v)
    rng = np.random.default_rng(seed)

    # surface samples (uniform by area)
    S, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=rng)
    S = S.astype(np.float32)
    s_tree = _kd(S)
    spacing = np.sqrt(mesh.area / n_samples)

    # one streaming pass over the cloud in chunks:
    #  - drop points more than ~100 mm from the surface (nearest surface sample)
    #  - coverage: nearest cloud point for every surface sample, min over chunks
    best = np.full(len(S), np.inf, np.float32)
    n_keep = 0
    CH = 5_000_000
    for a in range(0, n, CH):
        P = np.stack([v["x"][a:a + CH], v["y"][a:a + CH], v["z"][a:a + CH]], 1).astype(np.float32)
        d, _ = s_tree.query(P, k=1, distance_upper_bound=0.100 + 2 * spacing, workers=-1)
        k = np.isfinite(d)
        n_keep += int(k.sum())
        Pk = P[k]
        del P, d
        if len(Pk):
            dd, _ = _kd(Pk).query(S, k=1, distance_upper_bound=0.101, workers=-1)
            np.minimum(best, dd.astype(np.float32), out=best)
        del Pk

    # exact RMS on a random subset of points (points > 100 mm are excluded)
    sub = np.sort(rng.choice(n, min(n, n_rms), replace=False))
    Psub = np.stack([v["x"][sub], v["y"][sub], v["z"][sub]], 1).astype(np.float64)
    d_exact, _, _ = pcu.closest_points_on_mesh(Psub, V, F)
    ok = d_exact <= 0.100
    rms_mm = float(np.sqrt(np.mean(d_exact[ok] ** 2)) * 1000) if ok.any() else float("nan")
    within3 = float((d_exact[ok] <= 0.003).mean()) if ok.any() else 0.0
    keep = np.zeros(1, bool); keep_sum = n_keep
    if save_misses:
        np.savez_compressed(save_misses, samples=S, best=best)
    return {
        "points_total": int(n),
        "points_within_100mm": int(keep_sum),
        "points_within_3mm_pct": round(100 * within3, 2),
        "rms_point_error_mm": round(rms_mm, 3),
        "coverage_3mm_pct": round(100 * float((best <= 0.003).mean()), 3),
        "coverage_10mm_pct": round(100 * float((best <= 0.010).mean()), 3),
        "coverage_100mm_pct": round(100 * float((best <= 0.100).mean()), 3),
        "surface_area_m2": round(float(mesh.area), 1),
        "surface_samples": int(n_samples),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stl")
    ap.add_argument("ply")
    ap.add_argument("--samples", type=int, default=2_000_000)
    ap.add_argument("--save-misses", default=None, help="write per-sample nearest distances (.npz) for analysis")
    a = ap.parse_args()
    json.dump(score(a.stl, a.ply, a.samples, save_misses=a.save_misses), sys.stdout, indent=2)
    print()
