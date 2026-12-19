# Hangar Scan Challenge - autonomous multi-robot scanning

An autonomous system that finds an unknown object in an 80 x 72 m hangar and
returns one stitched point cloud (PLY, hangar world frame).

* **Hardware (all commercial):** 4 Freefly Astro Max drones and 2 Clearpath
  Husky A300 rovers, each with a Photoneo MotionCam-3D L+ structured-light
  scanner and a Livox Mid-360 lidar; 4 Livox Mid-360 roof lidars; a surveyed
  floor fiducial grid. 18 of the 20 allowed perception sensors. See
  `config/sensors.yaml` (specs, datasheet links, simulated noise) and `docs/BOM.pdf`.
* **Rule boundary:** only `hangarscan/truth/` opens the object STL (ray casts
  and collision checks). `hangarscan/pipeline/` sees sensor measurements and
  the hangar STL only, and estimates every pose itself. `hangarscan/executor.py`
  is the only module that imports both.

## Run locally

Requires Python 3.11+ on Linux, macOS or Windows (x86-64; `embreex` provides
the ray caster). 8 GB RAM is enough; a 787-size run takes 60-90 min on 2 CPU cores.

```bash
pip install -r requirements.txt
python run.py --hangar data/hangar.stl --object path/to/object.stl --out out/scan.ply
```

Outputs:

* `out/scan.ply` - the stitched point cloud (binary PLY: x, y, z float32 in metres, `sensor` uint8)
* `out/work/run_log.json` - time to full scan, collisions, batteries, localisation stats, robot traces
* `out/work/frames_meta.pkl` - registered frame poses (for the replay)

Score a result against ground truth (judge side, uses the object STL):

```bash
python judge/score.py path/to/object.stl out/scan.ply
```

Build and open the 3D replay (real product models, paths, fields of view, fiducials, collisions, fast-forward):

```bash
python -m hangarscan.replay --work out/work --hangar data/hangar.stl --object path/to/object.stl --dest viewer/run
python -m http.server -d viewer 8000     # then open http://localhost:8000/?run=run/
```

## Shareable link (background mode)

`space/` holds a FastAPI app (Hugging Face Space, Docker SDK; see `Dockerfile`).
Upload an object STL, follow the live log, then download the PLY, the JSON
report and the 3D replay when the run is complete.

```bash
uvicorn space.app:app --host 0.0.0.0 --port 7860
```

## Code map

| Path | Side | What it does |
|---|---|---|
| `hangarscan/truth/world.py` | truth | loads hangar + object, ray casting (Embree), clearance queries |
| `hangarscan/truth/sensors.py` | truth | MotionCam-3D L+ and Livox Mid-360 simulators (noise, bias, dropout) |
| `hangarscan/truth/robots.py` | truth | true motion, odometry noise, batteries, collision geometry |
| `hangarscan/truth/fiducials.py` | truth | floor tag detection in the scanner's texture image |
| `hangarscan/pipeline/hangar_map.py` | pipeline | hangar STL map: localisation reference, structure mask |
| `hangarscan/pipeline/occupancy.py` | pipeline | occupied / free / unknown map from sensed rays |
| `hangarscan/pipeline/planner.py` | pipeline | view candidates, set cover, sectors, tours, A* |
| `hangarscan/pipeline/core.py` | pipeline | roof-lidar self-calibration and search, robot localisation, frame bookkeeping, anchor surface |
| `hangarscan/pipeline/icp.py` | pipeline | point-to-plane ICP with priors |
| `hangarscan/pipeline/adjust.py` | pipeline | global Levenberg-Marquardt adjustment of all frame poses |
| `hangarscan/pipeline/merge.py` | pipeline | tiled voxel merge, streamed PLY writer |
| `hangarscan/executor.py` | both | mission phases, moves robots, passes measurements, logs collisions |
| `judge/score.py` | truth | challenge metric (3 mm coverage, RMS with 100 mm cut) |
| `tools/make_robust.py` | test data | eight varied test objects (tiny, tall, flat, hollow, overhang, near wall, yawed jet) |
| `tools/run_robust.sh` | test | runs and scores a list of test objects |
| `viewer/` | - | three.js replay viewer and product models |
| `docs/demo.mp4` | - | 58 s demo video of the 787 run |
| `space/` | - | web service for the shareable link |

## Shareable link (judges)

**Link:** https://github.com/JasonLClt/hangar-scan/issues/new?template=scan-request.yml

Open a "Scan an object" issue and drag the object STL (or a .zip of it) into the form. A
GitHub-hosted runner runs the whole autonomous mission in the background
(`.github/workflows/scan-request.yml`) and replies on the issue with:

* the stitched point cloud `scan.ply` (hangar world frame, metres) as a download on the run page,
* the run report (time to full scan, frames, collision log),
* a link to the 3D replay on GitHub Pages: product models, joint motion, paths, sensor
  fields of view, fiducials and collisions.

A small part takes about 10 minutes, an airliner about 90. Comment `/rescan` on the issue to
run it again. Example replay (Boeing 787-10): https://jasonlclt.github.io/hangar-scan/?run=runs/787/

## Product models in the viewer

* Freefly Astro Max: vendor CAD (890-00213 Assembly Astro Max, STEP from Freefly's Astro drawings and CAD page), tessellated and reduced.
* Livox Mid-360: vendor CAD (mid-360-asm, STEP from the Livox downloads centre), tessellated and reduced.
* Clearpath Husky A300: Clearpath's published robot description meshes, with the mast and pan-tilt as moving joints.
* Photoneo MotionCam-3D L+: built to the published 628 x 86 x 68 mm housing and 550 mm baseline (vendor CAD sits behind a registration form).
