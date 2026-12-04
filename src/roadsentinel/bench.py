"""Bench A: vehicle detection. The rules are written down in docs/bench-vehicles.md.

    python -m roadsentinel.bench run --model models/dfine_s_coco/model.onnx --out runs/dfine.json
    python -m roadsentinel.bench score runs/dfine.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import __version__, sources
from .manifest import file_sha256
from .metrics import cluster_bootstrap

VERSION = "0.2"
# 0.2 lets a prediction have no group (null). Results written for 0.1 score the same.
READABLE_VERSIONS = {"0.1", VERSION}
SAMPLE = "uvh-26-sample-v1"
GROUPS = ("two_wheeler", "three_wheeler", "car_like", "heavy")
SOURCE_GROUPS = {
    "Two-wheeler": "two_wheeler", "Bicycle": "two_wheeler",
    "Three-wheeler": "three_wheeler",
    "Hatchback": "car_like", "Sedan": "car_like", "SUV": "car_like", "MUV": "car_like",
    "Van": "car_like",
    "Bus": "heavy", "Mini-bus": "heavy", "Truck": "heavy",
    "LCV": None, "Tempo-traveller": None, "Other": None, "Others": None,
}
COCO_GROUPS = {"motorcycle": "two_wheeler", "bicycle": "two_wheeler", "car": "car_like",
               "bus": "heavy", "truck": "heavy"}
THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
OPERATING_SCORE = 0.5
MAX_DETECTIONS = 300
RUN_MIN_SCORE = 0.01


class BenchError(Exception):
    pass


def load_truth(labels: dict, files: list[str]) -> dict[str, list[tuple[tuple, str]]]:
    """COCO-style labels to {file name: [(x1, y1, x2, y2), source class]} for the listed files."""
    names = {c["id"]: c["name"] for c in labels["categories"]}
    unknown = sorted(set(names.values()) - set(SOURCE_GROUPS))
    if unknown:
        raise BenchError(f"label classes with no mapping: {', '.join(unknown)}")
    wanted = set(files)
    ids = {}
    for image in labels["images"]:
        name = Path(image["file_name"]).name
        if name in wanted:
            if name in ids.values():
                raise BenchError(f"two labelled images are called {name}")
            ids[image["id"]] = name
    missing = sorted(wanted - set(ids.values()))
    if missing:
        raise BenchError(f"{len(missing)} images have no label entry, for example {missing[0]}")
    truth: dict[str, list] = {name: [] for name in files}
    for annotation in labels["annotations"]:
        name = ids.get(annotation["image_id"])
        if name:
            x, y, w, h = annotation["bbox"]
            truth[name].append(((x, y, x + w, y + h), names[annotation["category_id"]]))
    return truth


def overlaps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over union of every box in a (n, 4) with every box in b (m, 4)."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(high - low, 0, None), axis=2)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), axis=1)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match(iou: np.ndarray, ignored: np.ndarray, threshold: float) -> tuple[list, np.ndarray]:
    """Predictions (rows, already in score order) against labels (columns).

    Returns one outcome per prediction ('hit', 'miss' or 'ignored') and which labels were matched.
    A real label is preferred to an ignored one, and each label is used once.
    """
    used = np.zeros(iou.shape[1], dtype=bool)
    outcomes = []
    for row in iou:
        outcome = "miss"
        for wanted, result in ((~ignored, "hit"), (ignored, "ignored")):
            open_labels = np.flatnonzero(wanted & ~used & (row >= threshold))
            if len(open_labels):
                used[open_labels[row[open_labels].argmax()]] = True
                outcome = result
                break
        outcomes.append(outcome)
    return outcomes, used


def average_precision(scored: list[tuple[float, bool]], positives: int) -> float | None:
    """scored = (score, is a hit) for every counted prediction. 101-point interpolation."""
    if positives == 0:
        return None
    if not scored:
        return 0.0
    hits = np.array([hit for _, hit in sorted(scored, key=lambda s: -s[0])], dtype=float)
    true = np.cumsum(hits)
    recall = true / positives
    precision = true / np.arange(1, len(hits) + 1)
    best_after = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.searchsorted(recall, np.linspace(0, 1, 101) - 1e-12)
    return float(np.mean([best_after[i] if i < len(best_after) else 0.0 for i in points]))


def _longer_side(box) -> float:
    return max(box[2] - box[0], box[3] - box[1])


def _inside(box, region) -> float:
    """Share of box's area that lies inside region."""
    width = min(box[2], region[2]) - max(box[0], region[0])
    height = min(box[3], region[3]) - max(box[1], region[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    return max(0, width) * max(0, height) / area if area > 0 else 0.0


def _set_aside(outcomes: list, detections: list, regions: list, min_side: float) -> list:
    """An unmatched prediction that is too small, or mostly in an ignore area, counts neither way."""
    return ["ignored" if outcome == "miss" and (
        _longer_side(d["box"]) < min_side or any(_inside(d["box"], r) >= 0.5 for r in regions))
        else outcome for outcome, d in zip(outcomes, detections)]


def _evaluate(truth: dict, predictions: dict, group: str | None,
              ignore_regions: dict, min_side: float) -> dict:
    """group=None scores any vehicle."""
    scored = {t: [] for t in THRESHOLDS}
    positives = 0
    point_hits = point_misses = 0
    found: dict[str, list[tuple[str, bool]]] = {}
    for name, labels in truth.items():
        if group is not None:
            labels = [x for x in labels if SOURCE_GROUPS[x[1]] in (group, None)]
        ignored = np.array([(group is not None and SOURCE_GROUPS[c] is None)
                            or _longer_side(b) < min_side for b, c in labels], dtype=bool)
        regions = ignore_regions.get(name, [])
        positives += int((~ignored).sum())
        chosen = sorted(predictions.get(name, []), key=lambda d: -d["score"])[:MAX_DETECTIONS]
        if group is not None:
            chosen = [d for d in chosen if d["group"] == group]
        iou = overlaps(np.array([d["box"] for d in chosen], dtype=float).reshape(-1, 4),
                       np.array([b for b, _ in labels], dtype=float).reshape(-1, 4))
        for threshold in THRESHOLDS:
            outcomes, _ = match(iou, ignored, threshold)
            outcomes = _set_aside(outcomes, chosen, regions, min_side)
            scored[threshold] += [(d["score"], o == "hit")
                                  for d, o in zip(chosen, outcomes) if o != "ignored"]
        confident = sum(d["score"] >= OPERATING_SCORE for d in chosen)  # a prefix: sorted
        outcomes, used = match(iou[:confident], ignored, 0.5)
        outcomes = _set_aside(outcomes, chosen[:confident], regions, min_side)
        point_hits += outcomes.count("hit")
        point_misses += outcomes.count("miss")
        found[name] = [(c, bool(u)) for (_, c), u, skip in zip(labels, used, ignored) if not skip]
    ap = {t: average_precision(scored[t], positives) for t in THRESHOLDS}
    counted = point_hits + point_misses
    return {
        "labels": positives,
        "ap50": ap[0.5],
        "ap": None if positives == 0 else float(np.mean(list(ap.values()))),
        "precision": point_hits / counted if counted else None,
        "recall": point_hits / positives if positives else None,
        "found": found,
    }


def score(truth: dict, predictions: dict, ignore_regions: dict | None = None,
          min_side: float = 0) -> dict:
    """ignore_regions and min_side are for hand-labelled data; UVH-26 uses neither."""
    ignore_regions = ignore_regions or {}
    absent = sorted(set(truth) - set(predictions))
    extra = sorted(set(predictions) - set(truth))
    if absent or extra:
        raise BenchError(f"result must list exactly the sample's images: "
                         f"{len(absent)} missing, {len(extra)} unexpected")
    for detections in predictions.values():
        for d in detections:
            if d["group"] not in (*GROUPS, None) or len(d["box"]) != 4 or not 0 <= d["score"] <= 1:
                raise BenchError(f"bad detection: {d}")
    any_vehicle = _evaluate(truth, predictions, None, ignore_regions, min_side)
    per_image = any_vehicle.pop("found")
    by_class: dict[str, list[bool]] = defaultdict(list)
    for items in per_image.values():
        for source_class, hit in items:
            by_class[source_class].append(hit)
    any_vehicle["recall_interval"] = cluster_bootstrap(
        [[float(hit) for _, hit in items] for items in per_image.values()],
        lambda values: sum(values) / len(values), rounds=1000)
    groups = {}
    for group in GROUPS:
        groups[group] = _evaluate(truth, predictions, group, ignore_regions, min_side)
        del groups[group]["found"]
    return {
        "images": len(truth),
        "any_vehicle": any_vehicle,
        "groups": groups,
        "recall_by_source_class": {
            name: {"labels": len(hits), "found": sum(hits), "recall": sum(hits) / len(hits)}
            for name, hits in sorted(by_class.items(), key=lambda kv: -len(kv[1]))},
    }


def _sample_files(root: Path) -> tuple[list[Path], Path, str]:
    """The pinned sample on disk, every file checked against its published hash."""
    source = sources.find(sources.load(), SAMPLE)
    images, labels = [], None
    for expected in source["files"]:
        path = root / expected["path"]
        if not path.is_file():
            raise BenchError(f"{path} is missing. Run: python -m roadsentinel.sources fetch {SAMPLE}")
        if file_sha256(path) != expected["sha256"]:
            raise BenchError(f"{path} does not match its published hash")
        if path.suffix == ".json":
            labels = path
        else:
            images.append(path)
    listing = json.loads(sources.CATALOGUE.with_name("uvh26_sample_v1.json").read_text("utf-8"))
    return images, labels, listing["revision"]


def run(detector, images: list[Path], progress=lambda done: None,
        groups: dict = COCO_GROUPS) -> list[dict]:
    """`groups` maps the detector's vehicle labels to bench groups (or None). Others are dropped."""
    import cv2

    rows = []
    for number, path in enumerate(images, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise BenchError(f"could not read {path}")
        kept = [d for d in detector.detect(image) if d.label in groups]
        kept.sort(key=lambda d: -d.score)
        rows.append({"file": path.name, "detections": [
            {"box": [round(v, 1) for v in d.box], "group": groups[d.label],
             "score": round(d.score, 4)} for d in kept[:MAX_DETECTIONS]]})
        progress(number)
    return rows


def _show(report: dict) -> str:
    fmt = lambda v: "   -  " if v is None else f"{100 * v:5.1f}%"
    lines = [f"{report['images']} images",
             f"{'':14}{'labels':>8}{'AP50':>8}{'AP':>8}{'prec':>8}{'recall':>8}"]
    rows = [("any vehicle", report["any_vehicle"]), *report["groups"].items()]
    for name, r in rows:
        lines.append(f"{name:14}{r['labels']:8}" + "".join(
            f"{fmt(r[k]):>8}" for k in ("ap50", "ap", "precision", "recall")))
    interval = report["any_vehicle"]["recall_interval"]
    if interval:
        lines.append(f"any-vehicle recall, 95% interval over images: "
                     f"{fmt(interval[0])} to {fmt(interval[1])}")
    lines.append(f"recall by source class (any vehicle, score {OPERATING_SCORE}):")
    lines += [f"  {n:18}{r['found']:6} of {r['labels']:<6}{fmt(r['recall'])}"
              for n, r in report["recall_by_source_class"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoadSentinel Bench A: vehicle detection.")
    parser.add_argument("--root", type=Path, default=Path("."))
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="run a built-in adapter")
    runner.add_argument("--adapter", choices=("dfine", "uvh-rtdetr"), default="dfine",
                        help="uvh-rtdetr is experimental and needs PyTorch and Transformers")
    runner.add_argument("--model", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    scorer = commands.add_parser("score")
    scorer.add_argument("result", type=Path)
    scorer.add_argument("--report", type=Path, help="also write the scores as JSON")
    args = parser.parse_args(argv)
    try:
        images, labels, revision = _sample_files(args.root)
        if args.command == "run":
            if args.adapter == "dfine":
                from .detect import DFineOnnx

                detector, groups = DFineOnnx(args.model, min_score=RUN_MIN_SCORE), COCO_GROUPS
            else:
                from .rtdetr_uvh import UvhRtDetr

                detector = UvhRtDetr(args.model, min_score=RUN_MIN_SCORE)
                groups = SOURCE_GROUPS
            started = time.perf_counter()
            rows = run(detector, images,
                       lambda n: n % 25 == 0 and print(f"{n} of {len(images)}", flush=True),
                       groups)
            result = {
                "bench": "vehicles", "version": VERSION,
                "system": {"name": detector.name, "model_sha256": detector.fingerprint,
                           "settings": {"min_score": RUN_MIN_SCORE, "code": __version__},
                           "seconds": round(time.perf_counter() - started, 1)},
                "data": {"revision": revision, "labels_sha256": file_sha256(labels),
                         "sample": SAMPLE},
                "images": rows,
            }
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result), encoding="utf-8")
            print(f"wrote {args.out}")
        else:
            result = json.loads(args.result.read_text(encoding="utf-8"))
            if result.get("bench") != "vehicles" or result.get("version") not in READABLE_VERSIONS:
                raise BenchError(f"this scorer reads vehicles results, versions "
                                 f"{', '.join(sorted(READABLE_VERSIONS))}")
            if result["data"].get("labels_sha256") != file_sha256(labels):
                raise BenchError("the result was made against a different label file")
            names = [r["file"] for r in result["images"]]
            if len(names) != len(set(names)):
                raise BenchError("an image is listed twice")
            truth = load_truth(json.loads(labels.read_text(encoding="utf-8")),
                               [p.name for p in images])
            report = score(truth, {r["file"]: r["detections"] for r in result["images"]})
            print(f"{result['system']['name']} on {SAMPLE} (a sample, not the full split)")
            print(_show(report))
            if args.report:
                args.report.write_text(json.dumps(
                    {"system": result["system"], "data": result["data"], **report}, indent=1),
                    encoding="utf-8")
    except (BenchError, sources.SourceError, OSError, KeyError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
