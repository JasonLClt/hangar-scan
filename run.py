"""Run one full autonomous scan.

    python run.py --hangar data/hangar.stl --object data/b787_10.stl --out out/scan.ply

The object STL is passed ONLY to the truth-side simulator (hangarscan/truth),
which uses it to answer ray casts and collision checks. The pipeline
(hangarscan/pipeline) receives the hangar STL and sensor measurements only.
"""
import argparse
import os
import time

from hangarscan.executor import Run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hangar", default="data/hangar.stl")
    ap.add_argument("--object", required=True)
    ap.add_argument("--out", default="out/scan.ply")
    ap.add_argument("--work", default="out/work")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--voxel-mm", type=float, default=4.0)
    ap.add_argument("--resume", action="store_true",
                    help="skip the mission and stitch the frames journalled by a run that was cut short")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t = time.time()
    r = Run(a.hangar, a.object, a.out, a.work, seed=a.seed, out_voxel=a.voxel_mm / 1000)
    r.resume() if a.resume else r.run()
    print(f"done in {time.time() - t:.0f} s wall time -> {a.out}")


if __name__ == "__main__":
    main()
