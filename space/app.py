"""Shareable link: background-mode web service (Hugging Face Space, Docker).

Judges upload an object STL; the run starts in the background; the page shows
progress and, when the run is complete, links to the stitched PLY, the run
report and the 3D replay (real product models, paths, fields of view,
fiducials, collisions, with fast-forward playback).

    uvicorn space.app:app --host 0.0.0.0 --port 7860
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = os.path.join(ROOT, "jobs")
HANGAR = os.path.join(ROOT, "data", "hangar.stl")
os.makedirs(JOBS, exist_ok=True)

app = FastAPI(title="Hangar Scan Challenge - autonomous scan")
app.mount("/viewer", StaticFiles(directory=os.path.join(ROOT, "viewer"), html=True), name="viewer")
app.mount("/jobs", StaticFiles(directory=JOBS), name="jobs")

_queue_lock = threading.Lock()      # one run at a time (2 vCPU)


def _run(job):
    d = os.path.join(JOBS, job)
    with _queue_lock:
        st = json.load(open(os.path.join(d, "status.json")))
        st.update(state="running", started=time.time())
        json.dump(st, open(os.path.join(d, "status.json"), "w"))
        cmd = [sys.executable, "-W", "ignore", "-u", os.path.join(ROOT, "run.py"),
               "--hangar", st["hangar"], "--object", os.path.join(d, "object.stl"),
               "--out", os.path.join(d, "scan.ply"), "--work", os.path.join(d, "work")]
        with open(os.path.join(d, "run.log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        if rc == 0:
            subprocess.call([sys.executable, "-m", "hangarscan.replay", "--work", os.path.join(d, "work"),
                             "--hangar", st["hangar"], "--object", os.path.join(d, "object.stl"),
                             "--dest", os.path.join(d, "replay")], cwd=ROOT)
            shutil.copy(os.path.join(d, "work", "run_log.json"), os.path.join(d, "report.json"))
            shutil.rmtree(os.path.join(d, "work", "frames"), ignore_errors=True)
        st.update(state="done" if rc == 0 else "failed", finished=time.time(), returncode=rc)
        json.dump(st, open(os.path.join(d, "status.json"), "w"))


@app.post("/api/jobs")
async def create_job(object_stl: UploadFile = File(...), hangar_stl: UploadFile = File(None),
                     email: str = Form("")):
    job = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = os.path.join(JOBS, job)
    os.makedirs(d)
    with open(os.path.join(d, "object.stl"), "wb") as f:
        shutil.copyfileobj(object_stl.file, f)
    hangar = HANGAR
    if hangar_stl is not None and hangar_stl.filename:
        hangar = os.path.join(d, "hangar.stl")
        with open(hangar, "wb") as f:
            shutil.copyfileobj(hangar_stl.file, f)
    json.dump({"job": job, "state": "queued", "created": time.time(), "hangar": hangar,
               "object_name": object_stl.filename, "email": email},
              open(os.path.join(d, "status.json"), "w"))
    threading.Thread(target=_run, args=(job,), daemon=True).start()
    return {"job": job, "status_url": f"/job/{job}"}


@app.get("/api/jobs/{job}")
def job_status(job: str):
    d = os.path.join(JOBS, job)
    st = json.load(open(os.path.join(d, "status.json")))
    tail = ""
    lp = os.path.join(d, "run.log")
    if os.path.exists(lp):
        tail = "".join(open(lp).readlines()[-25:])
    st["log_tail"] = tail
    return JSONResponse(st)


@app.get("/api/jobs/{job}/scan.ply")
def download(job: str):
    return FileResponse(os.path.join(JOBS, job, "scan.ply"), filename=f"scan_{job}.ply",
                        media_type="application/octet-stream")


@app.get("/job/{job}", response_class=HTMLResponse)
def job_page(job: str):
    return open(os.path.join(ROOT, "space", "job.html")).read().replace("__JOB__", job)


@app.get("/", response_class=HTMLResponse)
def index():
    return open(os.path.join(ROOT, "space", "index.html")).read()
