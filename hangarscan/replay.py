"""Build the replay bundle for the web viewer from a finished run.

    python -m hangarscan.replay --work out/work --hangar data/hangar.stl --object obj.stl --dest site/run

Writes replay.json, cloud.bin (float32 x, y, z, capture time), cloud_tags.bin
(uint8 robot index), copies of the two STL files, and the product models.
"""
import argparse
import json
import os
import pickle
import shutil

import numpy as np

from .geom import transform

MODELS = os.path.join(os.path.dirname(__file__), "..", "viewer", "models")


def build(work, hangar_stl, object_stl, dest, per_frame=900, object_name=None, note=""):
    os.makedirs(dest, exist_ok=True)
    log = json.load(open(os.path.join(work, "run_log.json")))
    meta = pickle.load(open(os.path.join(work, "frames_meta.pkl"), "rb"))
    frames, poses = meta["frames"], meta["poses"]
    caps = log["captures"]
    kinds = log["robot_kinds"]
    rids = list(log["traces"].keys())
    rindex = {r: i + 1 for i, r in enumerate(rids)}
    # point cloud for the viewer: a sample of each registered frame, revealed at capture time
    rng = np.random.default_rng(0)
    P, Tm, Tag = [], [], []
    for f, T, c in zip(frames, poses, caps):
        pts = np.load(f["file"])
        if len(pts) > per_frame:
            pts = pts[rng.choice(len(pts), per_frame, replace=False)]
        w = transform(T, pts.astype(np.float64))
        keep = w[:, 2] > 0.01
        P.append(w[keep]); Tm.append(np.full(keep.sum(), c[0])); Tag.append(np.full(keep.sum(), rindex[f["rid"]]))
    P = np.concatenate(P).astype(np.float32); Tm = np.concatenate(Tm).astype(np.float32)
    Tag = np.concatenate(Tag).astype(np.uint8)
    np.concatenate([P, Tm[:, None]], axis=1).astype("<f4").tofile(os.path.join(dest, "cloud.bin"))
    Tag.tofile(os.path.join(dest, "cloud_tags.bin"))
    drain = {"drone": 1.0 / ((39 - 19 * 2.0 / 3.0) * 60), "rover": 1.0 / (8 * 3600)}
    robots = {r: {"kind": kinds[r], "track": log["traces"][r], "battery_per_s": drain[kinds[r]]} for r in rids}
    tags = []
    if "tags_surveyed_xy" in log:
        tags = log["tags_surveyed_xy"]
    events = [{"t": e.get("sim_t", 0.0), "msg": e["msg"]} for e in log["events"]
              if not e["msg"].startswith(("[truth-audit]", "[adjust] iter", "[pipeline]"))]
    out = {
        "meta": {"object": object_name or os.path.basename(object_stl), "note": note,
                 "time_to_full_scan_s": log["time_to_full_scan_s"],
                 "output_points": log["output"]["output_points"], "zmax": float(P[:, 2].max()) if len(P) else 10},
        "robots": robots, "captures": caps, "collisions": log["collisions"],
        "roof_lidars": log["roof_lidars"], "tags": tags, "events": events,
    }
    json.dump(out, open(os.path.join(dest, "replay.json"), "w"))
    shutil.copy(hangar_stl, os.path.join(dest, "hangar.stl"))
    shutil.copy(object_stl, os.path.join(dest, "object.stl"))
    if os.path.isdir(MODELS):
        shutil.copytree(MODELS, os.path.join(dest, "models"), dirs_exist_ok=True)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--hangar", default="data/hangar.stl")
    ap.add_argument("--object", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    print(build(a.work, a.hangar, a.object, a.dest))
