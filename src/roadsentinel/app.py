"""Local web app. It has no sign-in, so it must only listen on this computer."""

from __future__ import annotations

import csv
import importlib.util
import io
import os
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import plate_testset
from .detect import DFineOnnx
from .jobs import MAX_BYTES, JobError, JobManager
from .pipeline import VERSION
from .plate_models import load_plate_engine, plate_engine_status

WEB = Path(__file__).parent / "web"
PROJECT = Path(__file__).parents[2]
CSV_COLUMNS = ("vehicle", "type", "first_seen_s", "last_seen_s", "movement", "plate_status",
               "plate", "plate_confidence", "frames_counted", "notes")


def same_app(x_roadsentinel: str = Header(default="")) -> None:
    # A custom header forces a CORS preflight, so other websites cannot post to this local app.
    if x_roadsentinel != "1":
        raise HTTPException(403, "missing X-RoadSentinel header")


def default_jobs() -> JobManager:
    data = Path(os.environ.get("ROADSENTINEL_DATA", PROJECT / "data"))
    models = Path(os.environ.get("ROADSENTINEL_MODELS", PROJECT / "models"))
    uvh = models / "uvh26_rtdetrv2_s" / "UVH-26-MV-RT-DETRv2-S.pth"
    general = models / "dfine_s_coco" / "model.onnx"

    ready, why = plate_engine_status(models)
    plates = (lambda: load_plate_engine(models)) if ready else None

    has_torch = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
    if uvh.is_file() and has_torch:
        def vehicles():
            from .rtdetr_uvh import UvhVehicles  # India-trained, vehicles only

            return UvhVehicles(uvh)
    elif general.is_file():
        def vehicles():
            return DFineOnnx(general)  # the pipeline drops its people
    else:
        return JobManager(data / "jobs", None,
                          f"No vehicle model is installed. Expected one in {models}")
    return JobManager(data / "jobs", vehicles, load_plates=plates, plates_unavailable=why)


def _safe_cell(value) -> str:
    """Stop a spreadsheet from running a cell as a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def vehicles_csv(result: dict) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)
    for v in result["vehicles"]:
        plate = v["plate"] or {}
        writer.writerow(map(_safe_cell, (
            v["id"], v["type"], v["first_time"], v["last_time"], v["movement"],
            plate.get("status", "no_reader"), plate.get("text", ""), plate.get("confidence", ""),
            plate.get("frames_counted", ""), " ".join(v["notes"]))))
    return out.getvalue()


def create_app(jobs: JobManager | None = None, testsets: Path | None = None) -> FastAPI:
    if jobs is None:
        jobs = default_jobs()
    app = FastAPI(title="RoadSentinel", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def headers(request, call_next):
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_BYTES + (1 << 20):
            return JSONResponse({"detail": "upload is too large"}, status_code=413)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(JobError)
    async def job_error(_, error: JobError):
        return JSONResponse({"detail": str(error)}, status_code=error.status)

    @app.get("/")
    def landing():
        return FileResponse(WEB / "index.html")

    @app.get("/app")
    def workspace():
        return FileResponse(WEB / "app.html")

    @app.get("/api/videos")
    def videos():
        return {"ready": jobs.ready, "unavailable": jobs.unavailable,
                "plates_ready": jobs.plates_ready, "plates_unavailable": jobs.plates_unavailable,
                "max_bytes": MAX_BYTES, "videos": jobs.list()}

    @app.post("/api/videos", dependencies=[Depends(same_app)])
    def upload(file: UploadFile = File(...), stride: int = Form(0)):
        return jobs.submit(file.filename or "", file.file, stride)

    def current_result(job_id: str) -> dict:
        result = jobs.result(job_id)
        if result.get("version") != VERSION:
            raise HTTPException(409, "This video was analysed by an older version. "
                                     "Delete it and analyse it again.")
        return result

    @app.get("/api/videos/{job_id}/result")
    def result(job_id: str):
        return current_result(job_id)

    @app.get("/api/videos/{job_id}/vehicles.csv")
    def export(job_id: str):
        return Response(vehicles_csv(current_result(job_id)), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="vehicles.csv"'})

    @app.get("/api/videos/{job_id}/file")
    def video_file(job_id: str):
        path = jobs.path(job_id, jobs.get(job_id)["file"])
        # By default .ogg is guessed to be audio.
        media_type = "video/ogg" if path.suffix in {".ogg", ".ogv"} else None
        return FileResponse(path, media_type=media_type)

    @app.get("/api/videos/{job_id}/images/{name}")
    def image(job_id: str, name: str):
        found = current_result(job_id)["vehicles"]
        known = {v["snapshot"] for v in found}
        known |= {r["image"] for v in found if v["plate"] for r in v["plate"]["reads"]}
        if name not in known:
            raise HTTPException(404, "no such image")
        return FileResponse(jobs.path(job_id, name))

    @app.delete("/api/videos/{job_id}", dependencies=[Depends(same_app)])
    def delete(job_id: str):
        jobs.delete(job_id)
        return {"deleted": job_id}

    # Plate test sets: label crops by eye. Nothing here shows a model reading.
    sets_root = testsets or plate_testset.default_root()

    def test_set(name: str) -> Path:
        try:
            folder = plate_testset.set_dir(name, sets_root)
        except plate_testset.EvalError as error:
            raise HTTPException(404, str(error)) from None
        if not (folder / "items.json").is_file():
            raise HTTPException(404, "no such test set")
        return folder

    @app.get("/label")
    def label_page():
        return FileResponse(WEB / "label.html")

    @app.get("/api/testsets")
    def test_sets():
        names = sorted(p.parent.name for p in sets_root.glob("*/items.json")) if sets_root.is_dir() else []
        return {"sets": names}

    @app.get("/api/testsets/{name}")
    def test_set_items(name: str):
        items, labels = plate_testset.load(test_set(name))
        return {"name": name, "note": items["note"],
                "items": [{"id": r["id"], "crops": [x["crop"] for x in r["reads"]]}
                          for r in items["records"]],
                "labels": labels}

    @app.get("/api/testsets/{name}/crops/{file}")
    def test_set_crop(name: str, file: str):
        folder = test_set(name)
        items, _ = plate_testset.load(folder)
        if file not in {x["crop"] for r in items["records"] for x in r["reads"]}:
            raise HTTPException(404, "no such image")
        return FileResponse(folder / "crops" / file)

    @app.put("/api/testsets/{name}/labels/{item_id}", dependencies=[Depends(same_app)])
    def test_set_label(name: str, item_id: str, body: dict = Body(...)):
        try:
            return plate_testset.save_label(test_set(name), item_id, str(body.get("status", "")),
                                            str(body.get("plate", "")), str(body.get("labeller", "")))
        except plate_testset.EvalError as error:
            raise HTTPException(422, str(error)) from None

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
