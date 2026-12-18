"""Coarse surface model: surfels (centre, normal) from sensed points."""
import numpy as np
from scipy.spatial import cKDTree


def voxel_keys(pts, size):
    q = np.floor(pts / size).astype(np.int64)
    return (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)


def build_surfels(pts, view_origins, size=0.35, min_pts=6):
    """Group points into voxels; fit a plane per voxel; orient the normal toward
    the sensors that saw it. Returns centres (N,3), normals (N,3), counts (N,)."""
    pts = np.asarray(pts, float)
    keys = voxel_keys(pts, size)
    order = np.argsort(keys, kind="stable")
    k = keys[order]
    starts = np.r_[0, np.nonzero(np.diff(k))[0] + 1]
    ends = np.r_[starts[1:], len(k)]
    C, N, cnt = [], [], []
    for s, e in zip(starts, ends):
        if e - s < min_pts:
            continue
        idx = order[s:e]
        P = pts[idx]
        c = P.mean(0)
        w, v = np.linalg.eigh(np.cov((P - c).T))
        n = v[:, 0]
        if w[1] < 1e-6:            # degenerate (line-like) voxel
            continue
        view = (view_origins[idx] - P).mean(0)
        if np.dot(n, view) < 0:
            n = -n
        C.append(c)
        N.append(n)
        cnt.append(e - s)
    return np.array(C), np.array(N), np.array(cnt)


def merge_surfels(C_list, N_list, size=0.35):
    """Union of surfel sets, keeping one per voxel and normal direction."""
    C = np.concatenate(C_list)
    N = np.concatenate(N_list)
    # include a coarse normal octant in the key so opposite faces of thin parts survive
    oct_ = (N > 0).astype(np.int64) @ np.array([1, 2, 4])
    keys = voxel_keys(C, size) * 8 + oct_
    _, first = np.unique(keys, return_index=True)
    return C[first], N[first]


def remove_isolated(C, N, radius=1.0, min_neighbours=3):
    if len(C) == 0:
        return C, N
    t = cKDTree(C)
    n = np.array([len(x) for x in t.query_ball_point(C, radius)])
    keep = n > min_neighbours
    return C[keep], N[keep]
