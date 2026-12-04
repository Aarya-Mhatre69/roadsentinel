"""Uploaded videos and their analysis, one at a time. Files stay in the local data folder."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from . import video
from .detect import Detector
from .pipeline import Cancelled, analyse
from .plate_models import PlateEngine

MAX_BYTES = 500 * 1024 * 1024
MAX_JOBS = 20
EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".ogg", ".ogv"}
ACTIVE = {"queued", "running"}
MAX_STRIDE = 10
TARGET_FPS = 10  # automatic stride aims to analyse about this many frames per second of video


def auto_stride(fps: float) -> int:
    return min(MAX_STRIDE, max(1, round(fps / TARGET_FPS))) if fps > 0 else 2


class JobError(Exception):
    status = 400


class UnknownJob(JobError):
    status = 404


class JobManager:
    def __init__(self, root: Path, load_detector: Callable[[], Detector] | None,
                 unavailable: str = "",
                 load_plates: Callable[[], PlateEngine] | None = None,
                 plates_unavailable: str = ""):
        """load_detector is None when no model is installed; unavailable then says why.

        Without load_plates, vehicles are listed but no plates are read.
        """
        self.root = root
        self._load = load_detector
        self.unavailable = unavailable
        self._detector: Detector | None = None
        self._load_plates = load_plates
        self._plates: PlateEngine | None = None
        self.plates_unavailable = plates_unavailable
        self._jobs: dict[str, dict] = {}
        self._cancel: set[str] = set()
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._restore()

    @property
    def ready(self) -> bool:
        return self._load is not None

    @property
    def plates_ready(self) -> bool:
        return self._load_plates is not None

    def _restore(self) -> None:
        for meta in self.root.glob("*/job.json"):
            try:
                job = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if job.get("state") in ACTIVE:
                job.update(state="failed", error="the server stopped during analysis")
            self._jobs[job["id"]] = job

    def _save(self, job: dict) -> None:
        (self.root / job["id"] / "job.json").write_text(json.dumps(job), encoding="utf-8")

    def submit(self, filename: str, stream: BinaryIO, stride: int) -> dict:
        if not self.ready:
            raise JobError(self.unavailable or "no detector is installed")
        suffix = Path(filename or "").suffix.lower()
        if suffix not in EXTENSIONS:
            raise JobError(f"use a video file: {', '.join(sorted(EXTENSIONS))}")
        if not 0 <= stride <= MAX_STRIDE:
            raise JobError(f"analyse every 1st to every {MAX_STRIDE}th frame, or 0 for automatic")
        with self._lock:
            if len(self._jobs) >= MAX_JOBS:
                raise JobError(f"{MAX_JOBS} videos are stored. Delete one first.")
        job_id = uuid.uuid4().hex
        folder = self.root / job_id
        folder.mkdir(parents=True)
        # The stored name never comes from the upload.
        path = folder / f"video{suffix}"
        try:
            digest, size = hashlib.sha256(), 0
            with open(path, "wb") as target:
                while chunk := stream.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise JobError(f"file is larger than {MAX_BYTES // (1024 * 1024)} MB")
                    digest.update(chunk)
                    target.write(chunk)
            info = video.probe(path)
            if stride == 0:
                stride = auto_stride(info.nominal_fps)
        except (JobError, video.VideoError, OSError) as error:
            shutil.rmtree(folder, ignore_errors=True)
            raise JobError(str(error)) from error
        job = {
            "id": job_id, "name": Path(filename).name[:120], "file": path.name,
            "sha256": digest.hexdigest(), "bytes": size, "stride": stride,
            "reported_frames": info.reported_frames, "progress_frame": 0,
            "state": "queued", "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with self._lock:
            self._jobs[job_id] = job
            self._save(job)
        self._pool.submit(self._run, job_id)
        return dict(job)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job_id in self._cancel:
                return self._discard(job_id)
            job["state"] = "running"
        folder = self.root / job_id
        try:
            if self._detector is None:
                self._detector = self._load()
            if self._load_plates is not None and self._plates is None:
                self._plates = self._load_plates()
            result = analyse(
                folder / job["file"], self._detector, folder, job["stride"],
                progress=lambda frame: job.__setitem__("progress_frame", frame),
                cancelled=lambda: job_id in self._cancel,
                plates=self._plates,
                plate_progress=lambda done, total: job.__setitem__("plates_read", [done, total]))
            (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
            outcome = {"state": "done"}
        except Cancelled:
            return self._discard(job_id)
        except Exception as error:  # a worker must always record why it stopped
            outcome = {"state": "failed", "error": f"{type(error).__name__}: {error}"}
        with self._lock:
            if job_id in self._cancel:
                return self._discard(job_id)
            job.update(outcome)
            self._save(job)

    def _discard(self, job_id: str) -> None:
        with self._lock:
            self._jobs.pop(job_id, None)
            self._cancel.discard(job_id)
        shutil.rmtree(self.root / job_id, ignore_errors=True)

    def list(self) -> list[dict]:
        with self._lock:
            return sorted((dict(j) for j in self._jobs.values()
                           if j["id"] not in self._cancel),
                          key=lambda j: j["created_at"], reverse=True)

    def get(self, job_id: str) -> dict:
        with self._lock:
            if job_id not in self._jobs or job_id in self._cancel:
                raise UnknownJob("no such video")
            return dict(self._jobs[job_id])

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job["state"] in ACTIVE:
            # The worker removes the files once it has let go of them.
            with self._lock:
                self._cancel.add(job_id)
        else:
            self._discard(job_id)

    def path(self, job_id: str, name: str) -> Path:
        self.get(job_id)
        path = self.root / job_id / name
        if not path.is_file():
            raise UnknownJob("that file is not available")
        return path

    def result(self, job_id: str) -> dict:
        return json.loads(self.path(job_id, "result.json").read_text(encoding="utf-8"))

    def wait(self) -> None:
        """Block until queued work is finished. Used by tests."""
        self._pool.submit(lambda: None).result()
