"""Video in, one record per vehicle out, each with its best pictures and its plate.

1. Find vehicles in sampled frames and follow each one. People are ignored.
2. Keep each vehicle's best few pictures.
3. Find the plate in those pictures, read every usable crop, and let the readings vote.
4. Join tracks that are clearly the same vehicle: the same confirmed plate, never seen at once.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from . import video
from .detect import Detector
from .plate_models import PlateEngine, read_lines
from .plates import FrameRead, VoteConfig, vote
from .track import Tracker, TrackerConfig

VEHICLE_LABELS = {"car", "bus", "truck", "motorcycle", "bicycle", "auto_rickshaw"}
MAX_PROCESSED_FRAMES = 18_000
VERSION = 2  # of the result file


class Cancelled(Exception):
    pass


class Settings:
    """Starting values chosen by hand. None has been tuned on labelled data."""

    min_sightings = 5          # fewer is a "brief sighting", not counted as a vehicle
    views = 18                 # pictures kept per vehicle
    view_gap = 0.09            # seconds between kept pictures
    view_side = 1280           # longest side of a kept picture, in pixels
    snapshot_side = 640
    min_plate_width = 60       # plate width in source pixels needed to attempt a reading
    saved_reads = 8
    # A plate is never wider than this share of its vehicle box (0.41 was the most seen on the
    # development clips), so a vehicle narrower than min_plate_width / plate_share cannot give a
    # readable plate and its picture is not searched. Saves about 40% of plate searches.
    plate_share = 0.6


class Views:
    """The largest, most confidently detected pictures of one track, spread over time."""

    def __init__(self, settings):
        self.settings = settings
        self.items: list[dict] = []

    def offer(self, value: float, moment: float, make: Callable[[], dict]) -> None:
        near = [v for v in self.items if abs(v["time"] - moment) < self.settings.view_gap]
        if near:
            if value <= max(v["value"] for v in near):
                return
        elif len(self.items) >= self.settings.views:
            weakest = min(self.items, key=lambda v: v["value"])
            if value <= weakest["value"]:
                return
            near = [weakest]
        self.items = [v for v in self.items if v not in near]
        self.items.append({**make(), "value": value, "time": moment})


def _shrink(image: np.ndarray, side: int) -> tuple[np.ndarray, float]:
    scale = min(1.0, side / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image, scale


def _jpeg(image: np.ndarray, quality: int = 90) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise video.VideoError("could not encode an image")
    return encoded.tobytes()


def _write(path: Path, data: bytes) -> None:
    path.write_bytes(data)


def _view(frame, box, settings) -> dict:
    height, width = frame.image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = 0.04 * (x2 - x1), 0.04 * (y2 - y1)
    left, top = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
    right, bottom = int(min(width, x2 + pad_x)), int(min(height, y2 + pad_y))
    crop, scale = _shrink(frame.image[top:max(bottom, top + 2), left:max(right, left + 2)],
                          settings.view_side)
    return {"jpeg": _jpeg(crop, 95), "scale": scale, "frame": frame.index}


def sharpness(image: np.ndarray) -> float:
    grey = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (128, 64))
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def movement(first: tuple, last: tuple, frame_width: int) -> str:
    """How the box changed in the picture. It is not a compass or lane direction."""
    area = lambda b: max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    change = area(last) / area(first)
    shift = ((last[0] + last[2]) - (first[0] + first[2])) / 2
    if change < 0.7:
        return "moving away"
    if change > 1.4:
        return "coming closer"
    if abs(shift) > 0.15 * frame_width:
        return "left to right" if shift > 0 else "right to left"
    return "little change in view"


def read_plate(views: list[dict], engine: PlateEngine, settings, config: VoteConfig,
               out_dir: Path, track_id: int) -> dict:
    reads, details = [], []
    found_any, widest, searched, widest_vehicle = False, 0.0, 0, 0.0
    smallest_vehicle = settings.min_plate_width / settings.plate_share
    for view in sorted(views, key=lambda v: v["time"]):
        picture = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        vehicle_width = picture.shape[1] / view["scale"] / 1.08  # the view adds 4% on each side
        widest_vehicle = max(widest_vehicle, vehicle_width)
        if vehicle_width < smallest_vehicle:
            continue
        searched += 1
        found = engine.detector.find(picture)
        if not found:
            continue
        found_any = True
        (x1, y1, x2, y2), score = found[0]
        source_width = (x2 - x1) / view["scale"]
        widest = max(widest, source_width)
        if source_width < settings.min_plate_width:
            continue
        pad_x, pad_y = 0.02 * (x2 - x1), 0.04 * (y2 - y1)
        crop = picture[int(max(0, y1 - pad_y)):int(min(picture.shape[0], y2 + pad_y)),
                       int(max(0, x1 - pad_x)):int(min(picture.shape[1], x2 + pad_x))]
        if crop.size == 0:
            continue
        chars, rows = read_lines(engine.reader, crop, (x2 - x1) / (y2 - y1))
        if not chars:
            continue
        quality = max(0.05, min(1.0, source_width / 150)
                      * min(1.0, sharpness(crop) / 150) * score)
        read = FrameRead(view["frame"], chars, quality)
        reads.append(read)
        details.append({"frame": view["frame"], "time": round(view["time"], 2),
                        "text": read.text, "confidence": round(read.confidence, 3),
                        "quality": round(quality, 3), "width": round(source_width),
                        "rows": rows,
                        "crop": _jpeg(crop, 92)})
    widest = round(widest)
    if not reads:
        if not searched:
            return {"status": "unreadable", "widest": 0, "reads": [],
                    "reasons": [f"The vehicle was at most {round(widest_vehicle)} px wide in its "
                                f"pictures, too small to show a plate of at least "
                                f"{settings.min_plate_width} px."]}
        if not found_any:
            return {"status": "not_found", "widest": 0, "reads": [],
                    "reasons": ["No plate was found in this vehicle's pictures."]}
        reason = (f"The widest plate seen was {widest} px; at least "
                  f"{settings.min_plate_width} px is needed." if widest < settings.min_plate_width
                  else "A plate was found but no text could be read from it.")
        return {"status": "unreadable", "widest": widest, "reads": [], "reasons": [reason]}

    result = asdict(vote(reads, config))
    keep = sorted(details, key=lambda d: -d["quality"] * d["confidence"])[:settings.saved_reads]
    saved = []
    for number, item in enumerate(sorted(keep, key=lambda d: d["frame"])):
        name = f"plate-{track_id}-{number}.jpg"
        _write(out_dir / name, item.pop("crop"))
        saved.append({**item, "image": name, "counted": item["frame"] in result["used_frames"]})
    return {
        "status": result["status"], "text": result["plate"], "raw_vote": result["raw_vote"],
        "confidence": round(result["confidence"], 3), "format": result["format"],
        "positions": [round(p, 3) for p in result["position_confidence"]],
        "candidates": [[t, round(s, 3)] for t, s in result["candidates"][:3]],
        "frames_counted": len(result["used_frames"]), "frames_read": len(reads),
        "reasons": list(result["reasons"]), "widest": widest, "reads": saved,
    }


def _overlap_in_time(a: dict, b: dict) -> bool:
    return a["first_time"] <= b["last_time"] and b["first_time"] <= a["last_time"]


def group_tracks(records: list[dict]) -> tuple[list[list[dict]], list[str]]:
    """One group per vehicle. Only a matching CONFIRMED plate joins two tracks.

    Returns the groups and any plate that was read on two vehicles visible at the same time.
    """
    groups: list[list[dict]] = []
    by_plate: dict[str, list[list[dict]]] = {}
    clashes = []
    for record in sorted(records, key=lambda r: r["first_time"]):
        plate = record.get("plate") or {}
        if plate.get("status") != "confirmed":
            groups.append([record])
            continue
        existing = by_plate.setdefault(plate["text"], [])
        for group in existing:
            if not any(_overlap_in_time(member, record) for member in group):
                group.append(record)
                break
        else:
            if existing:
                clashes.append(plate["text"])
            group = [record]
            existing.append(group)
            groups.append(group)
    return groups, sorted(set(clashes))


PLATE_RANK = {"confirmed": 3, "unsure": 2, "unreadable": 1, "not_found": 0}


def _vehicle(number: int, group: list[dict], clashes: list[str]) -> dict:
    main = max(group, key=lambda r: r["best_value"])
    # Prefer a confirmed reading, then the one backed by the most frames.
    plates = [r["plate"] for r in group if r.get("plate")]
    plate = max(plates, key=lambda p: (PLATE_RANK[p["status"]], p.get("frames_counted", 0),
                                       p.get("confidence", 0))) if plates else None
    types: Counter = Counter()
    for record in group:
        types.update(record["type_votes"])
    best_type = types.most_common(1)[0][0]
    notes = []
    if len(group) > 1:
        notes.append(f"Joined from {len(group)} tracks that read the same confirmed plate.")
    if plate and plate.get("text") in clashes:
        notes.append("This plate was also read on another vehicle seen at the same time. "
                     "At least one of the readings is probably wrong.")
    return {
        "id": f"V{number:03d}", "tracks": [r["track"] for r in group], "type": best_type,
        "type_agreement": round(types[best_type] / sum(types.values()), 2),
        "first_time": round(min(r["first_time"] for r in group), 2),
        "last_time": round(max(r["last_time"] for r in group), 2),
        "sightings": sum(r["sightings"] for r in group),
        "best_score": round(max(r["best_score"] for r in group), 3),
        "largest_size": main["largest_size"], "movement": main["movement"],
        "snapshot": main["snapshot"], "snapshot_time": round(main["snapshot_time"], 2),
        "plate": plate, "notes": notes,
    }


def analyse(path: Path, detector: Detector, out_dir: Path, stride: int = 1,
            config: TrackerConfig = TrackerConfig(),
            progress: Callable[[int], None] = lambda frame: None,
            cancelled: Callable[[], bool] = lambda: False,
            plates: PlateEngine | None = None,
            settings=Settings, vote_config: VoteConfig = VoteConfig(),
            plate_progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    info = video.probe(path)
    tracker = Tracker(config)
    tracks: dict[int, dict] = {}
    views: dict[int, Views] = {}
    snapshots: dict[int, bytes] = {}
    timeline, samples = [], []
    started = time.perf_counter()

    for frame in video.frames(path, stride):
        if cancelled():
            raise Cancelled
        if len(samples) >= MAX_PROCESSED_FRAMES:
            raise video.VideoError(
                f"video is too long: over {MAX_PROCESSED_FRAMES} frames to process. "
                "Trim it or analyse fewer frames.")
        samples.append((frame.index, frame.time))
        found = [d for d in detector.detect(frame.image) if d.label in VEHICLE_LABELS]
        boxes = []
        for track, detection in tracker.update(found, frame.time):
            x1, y1, x2, y2 = detection.box
            record = tracks.setdefault(track.id, {
                "track": track.id, "first_time": frame.time, "first_box": detection.box,
                "sightings": 0, "best_score": 0.0, "best_value": 0.0,
                "largest_size": [0, 0], "type_votes": Counter()})
            record.update(last_time=frame.time, last_box=detection.box)
            record["sightings"] += 1
            record["best_score"] = max(record["best_score"], detection.score)
            record["type_votes"][detection.label] += detection.score
            if (x2 - x1) * (y2 - y1) > record["largest_size"][0] * record["largest_size"][1]:
                record["largest_size"] = [round(x2 - x1), round(y2 - y1)]
            boxes.append([track.id, round(x1), round(y1), round(x2), round(y2)])
            value = detection.score * (x2 - x1) * (y2 - y1)
            if value > record["best_value"]:
                record["best_value"] = value
                record["snapshot_time"] = frame.time
                picture = frame.image[int(y1):max(int(y2), int(y1) + 2),
                                      int(x1):max(int(x2), int(x1) + 2)]
                snapshots[track.id] = _jpeg(_shrink(picture, settings.snapshot_side)[0], 88)
            if plates is not None:
                views.setdefault(track.id, Views(settings)).offer(
                    value, frame.time, lambda: _view(frame, detection.box, settings))
        timeline.append({"t": round(frame.time, 4), "boxes": boxes})
        progress(frame.index + 1)

    kept = [r for r in tracks.values() if r["sightings"] >= settings.min_sightings]
    for number, record in enumerate(kept, 1):
        if cancelled():
            raise Cancelled
        track_id = record["track"]
        record["snapshot"] = f"vehicle-{track_id}.jpg"
        _write(out_dir / record["snapshot"], snapshots[track_id])
        record["movement"] = movement(record.pop("first_box"), record.pop("last_box"), info.width)
        record["plate"] = None
        if plates is not None:
            record["plate"] = read_plate(views.pop(track_id).items, plates, settings,
                                         vote_config, out_dir, track_id)
            plate_progress(number, len(kept))

    groups, clashes = group_tracks(kept)
    vehicles = [_vehicle(n, g, clashes) for n, g in enumerate(groups, 1)]
    vehicle_of = {t: v["id"] for v in vehicles for t in v["tracks"]}
    # The video overlay shows only counted vehicles, labelled with their vehicle number.
    for entry in timeline:
        entry["boxes"] = [[vehicle_of[b[0]], *b[1:]] for b in entry["boxes"] if b[0] in vehicle_of]

    status = Counter((v["plate"] or {}).get("status", "no_reader") for v in vehicles)
    return {
        "version": VERSION,
        "width": info.width, "height": info.height, "nominal_fps": info.nominal_fps,
        "stride": stride, "frames_processed": len(samples),
        "seconds_taken": round(time.perf_counter() - started, 2),
        "detector": detector.name, "detector_sha256": detector.fingerprint,
        "plate_models": None if plates is None else [
            {"name": m.name, "sha256": m.fingerprint} for m in (plates.detector, plates.reader)],
        "timestamps": video.timestamp_report(samples),
        "counts": {
            "vehicles": len(vehicles),
            "by_type": dict(Counter(v["type"] for v in vehicles).most_common()),
            "plates": {k: status.get(k, 0) for k in
                       ("confirmed", "unsure", "unreadable", "not_found", "no_reader")},
            "brief_sightings": len(tracks) - len(kept),
        },
        "vehicles": vehicles,
        "timeline": timeline,
    }
