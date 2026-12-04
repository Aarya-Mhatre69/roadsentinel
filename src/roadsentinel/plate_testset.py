"""A human-labelled plate test set, kept apart from anything used to choose settings.

    python -m roadsentinel.plate_testset prepare --name delhi-v1 --result CLIP=RESULT_DIR ...
    python -m roadsentinel.plate_testset status  --name delhi-v1
    python -m roadsentinel.plate_testset score   --name delhi-v1

`prepare` copies the plate crops of every vehicle with at least three of them out of finished
analyses, leaves out vehicles that are in the development set, and writes `items.json` with no
model reading in it, so the person labelling is not steered. Labels are typed in the app at
/label and saved in `labels.json`. `score` reads and votes on the fixed crops exactly as the app
does, so it measures plate reading and voting for the vehicles and crops that were found. It does
not measure detection or counting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from .reader_eval import EvalError, evaluate

PLATE_TEXT = re.compile(r"[A-Z0-9]{4,12}")
STATUSES = ("read", "unreadable")
MIN_READS = 3


def default_root() -> Path:
    import os

    return Path(os.environ.get("ROADSENTINEL_DATA", Path(__file__).parents[2] / "data")) / "testsets"


def set_dir(name: str, root: Path | None = None) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", name):
        raise EvalError(f"bad test set name {name!r}")
    return (root or default_root()) / name


def _same_vehicle(reads: list[dict], dev: list[dict]) -> bool:
    """A development record and a new one are the same vehicle when at least two crops come from
    the same frames with nearly the same plate width."""
    pairs = {(d["frame"], d.get("width")) for d in dev}
    matches = sum(any(f == r["frame"] and w is not None and abs(w - r["width"]) <= 3
                      for f, w in pairs) for r in reads)
    return matches >= 2


def prepare(results: list[tuple[str, Path]], out: Path, dev_truth: Path | None = None,
            min_reads: int = MIN_READS) -> dict:
    if out.exists() and any(out.iterdir()):
        raise EvalError(f"{out} already has files; a test set is never rebuilt in place")
    dev = json.loads(dev_truth.read_text(encoding="utf-8"))["records"] if dev_truth else []
    chosen, skipped_dev = [], 0
    for clip, folder in results:
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        for vehicle in result["vehicles"]:
            reads = (vehicle.get("plate") or {}).get("reads") or []
            if len(reads) < min_reads:
                continue
            same_clip = [d for d in dev if d["id"].split(":")[0] == clip]
            if any(_same_vehicle(reads, d["reads"]) for d in same_clip):
                skipped_dev += 1
                continue
            chosen.append((clip, folder, vehicle, reads))
    # A fixed order unrelated to clip or time, so neighbours do not hint at each other.
    chosen.sort(key=lambda c: hashlib.sha256(f"{c[0]}:{c[2]['id']}".encode()).hexdigest())
    (out / "crops").mkdir(parents=True)
    records = []
    for number, (clip, folder, vehicle, reads) in enumerate(chosen, 1):
        item = {"id": f"t{number:03d}", "source": f"{clip}:{vehicle['id']}", "reads": []}
        for k, read in enumerate(reads):
            name = f"{item['id']}-{k}.jpg"
            shutil.copyfile(folder / read["image"], out / "crops" / name)
            item["reads"].append({"crop": name, "frame": read["frame"],
                                  "quality": read["quality"], "width": read["width"]})
        records.append(item)
    items = {"made": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "note": "Labels must come from a person reading the crops, without model readings. "
                     "Never choose settings with this set.",
             "left_out_development_vehicles": skipped_dev, "records": records}
    (out / "items.json").write_text(json.dumps(items, indent=1), encoding="utf-8")
    (out / "labels.json").write_text(json.dumps({"labels": {}}, indent=1), encoding="utf-8")
    return items


def load(folder: Path) -> tuple[dict, dict]:
    items = json.loads((folder / "items.json").read_text(encoding="utf-8"))
    labels = json.loads((folder / "labels.json").read_text(encoding="utf-8"))["labels"]
    return items, labels


def save_label(folder: Path, item_id: str, status: str, plate: str = "", labeller: str = "") -> dict:
    items, labels = load(folder)
    if item_id not in {r["id"] for r in items["records"]}:
        raise EvalError(f"no item {item_id}")
    if status == "clear":
        labels.pop(item_id, None)
    else:
        plate = re.sub(r"[\s-]", "", plate).upper()
        if status not in STATUSES:
            raise EvalError(f"status must be one of {STATUSES}")
        if status == "read" and not PLATE_TEXT.fullmatch(plate):
            raise EvalError("a plate is 4 to 12 letters and digits")
        labels[item_id] = {"status": status, "plate": plate if status == "read" else "",
                           "labeller": labeller[:40],
                           "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = folder / "labels.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"labels": labels}, indent=1), encoding="utf-8")
    temporary.replace(path)
    return labels.get(item_id, {})


def wilson_lower(successes: int, total: int, z: float = 1.96) -> float:
    if total == 0:
        return 0.0
    p = successes / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - spread) / (1 + z * z / total)


def score(folder: Path, reader) -> dict:
    items, labels = load(folder)
    readable, unreadable = [], []
    for record in items["records"]:
        label = labels.get(record["id"])
        if not label:
            continue
        reads = [{**r, "path": folder / "crops" / r["crop"]} for r in record["reads"]]
        if label["status"] == "read":
            readable.append({"id": record["id"], "truth": label["plate"], "reads": reads})
        else:  # a person could not read it: any confirmed plate here cannot be checked
            unreadable.append({"id": record["id"], "truth": "UNREADABLE", "reads": reads})
    if not readable:
        raise EvalError("no labelled plates yet; label some at /label")
    result = evaluate(reader, readable)
    confirmed_unreadable = sum(r["confirmed"] for r in evaluate(reader, unreadable)["rows"]) \
        if unreadable else 0
    right = result["confirmed"] - result["confirmed_wrong"]
    result.update({
        "items": len(items["records"]), "labelled": len(readable) + len(unreadable),
        "human_unreadable": len(unreadable), "confirmed_on_human_unreadable": confirmed_unreadable,
        "confirmed_precision_lower_95": round(wilson_lower(right, result["confirmed"]), 3),
    })
    return result


def report(r: dict) -> str:
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "n/a"
    return "\n".join([
        f"Labelled {r['labelled']} of {r['items']} vehicles ({r['human_unreadable']} unreadable to a person).",
        f"Exact plates:        {r['exact']}/{r['plates']} ({pct(r['exact'], r['plates'])})",
        f"Wrong characters:    {r['wrong_characters']}/{r['characters']} "
        f"({pct(r['wrong_characters'], r['characters'])})",
        f"Confirmed:           {r['confirmed']}/{r['plates']} ({pct(r['confirmed'], r['plates'])}), "
        f"wrong {r['confirmed_wrong']}; precision at least "
        f"{100 * r['confirmed_precision_lower_95']:.0f}% (95% Wilson)",
        f"Confirmed on plates a person could not read: {r['confirmed_on_human_unreadable']}",
        f"Single pictures exact: {r['single_pictures_exact']}/{r['single_pictures']}",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Human-labelled plate test set.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--name", required=True)
    p.add_argument("--result", action="append", required=True, metavar="CLIP=FOLDER",
                   help="a clip name and the folder of its finished analysis")
    p.add_argument("--dev", type=Path, default=Path("data/dev_plates/truth.json"))
    for command in ("status", "score"):
        sub.add_parser(command).add_argument("--name", required=True)
    args = parser.parse_args(argv)
    try:
        folder = set_dir(args.name)
        if args.command == "prepare":
            pairs = [tuple(r.split("=", 1)) for r in args.result]
            items = prepare([(c, Path(f)) for c, f in pairs], folder,
                            args.dev if args.dev.is_file() else None)
            print(f"{len(items['records'])} vehicles in {folder}; "
                  f"{items['left_out_development_vehicles']} development vehicles left out. "
                  "Label them at http://127.0.0.1:8765/label")
        elif args.command == "status":
            items, labels = load(folder)
            print(f"{len(labels)} of {len(items['records'])} labelled")
        else:
            from .plate_models import load_plate_engine

            models = Path(__file__).parents[2] / "models"
            print(report(score(folder, load_plate_engine(models).reader)))
    except (EvalError, OSError, ValueError, KeyError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
