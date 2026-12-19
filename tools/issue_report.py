"""Write the issue reply (markdown) for a finished scan run.
usage: issue_report.py <work dir> <run url> <pages url> <issue number>"""
import json, sys
work, run_url, pages, n = sys.argv[1:5]
L = json.load(open(f"{work}/run_log.json"))
col = L.get("collisions", [])
out = L.get("output", {})
lines = [
    "### Scan finished",
    "",
    f"| | |",
    f"|---|---|",
    f"| Time to full scan (simulated mission) | {L['time_to_full_scan_s']/60:.1f} min |",
    f"| Scanner frames | {L['frames']:,} |",
    f"| Output points | {out.get('output_points', 0):,} |",
    f"| Collisions | {len(col)} |",
    "",
    f"**Point cloud:** download the `scan-{n}` artifact (contains `scan.ply`, hangar world frame, metres) from the run page: {run_url}#artifacts",
    "",
    f"**3D replay** (product models, joint motion, paths, fields of view, fiducials, collisions): {pages}?run=runs/{n}/",
    "",
    "Run report and full log are in the same artifact (`run_log.json`, `run.log`).",
]
if col:
    lines += ["", "<details><summary>Collision log</summary>", "", "```", *[json.dumps(c) for c in col[:50]], "```", "</details>"]
print("\n".join(lines))
