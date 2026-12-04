"""Compare plate readers on real, labelled plate crops, read and voted exactly as the app does.

    python -m roadsentinel.reader_eval --reader models/plates/cct_s_v2_global.onnx --reader new.onnx

The first --reader is the one to beat. The truth file is JSON:

    {"records": [{"id": "...", "truth": "DL1AB1234",
                  "reads": [{"crop": "file.jpg", "frame": 12, "quality": 0.7}]}]}

with the pictures in a `crops` folder beside it. A score is only a TEST score if these plates were
never used to make or choose anything.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2

from .metrics import edit_distance
from .plate_models import OnnxPlateReader, PlateReader, read_lines
from .plates import FrameRead, VoteConfig, vote


class EvalError(Exception):
    pass


def load_truth(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8")).get("records")
    if not records:
        raise EvalError(f"{path} has no records")
    for record in records:
        if not re.fullmatch(r"[A-Z0-9]{4,12}", record.get("truth", "")) or not record.get("reads"):
            raise EvalError(f"bad record: {record.get('id')}")
        for read in record["reads"]:
            picture = path.parent / "crops" / Path(read["crop"]).name
            if not picture.is_file():
                raise EvalError(f"missing picture {picture}")
            read["path"] = picture
    return records


def evaluate(reader: PlateReader, records: Sequence[dict],
             config: VoteConfig = VoteConfig()) -> dict:
    rows = []
    crops = crops_exact = 0
    for record in records:
        readings = []
        for item in record["reads"]:
            image = cv2.imread(str(item["path"]))
            if image is None:
                raise EvalError(f"cannot read {item['path']}")
            chars, _ = read_lines(reader, image, image.shape[1] / image.shape[0])
            crops += 1
            if chars:
                read = FrameRead(item["frame"], chars, item["quality"])
                crops_exact += read.text == record["truth"]
                readings.append(read)
        result = vote(readings, config)
        rows.append({"id": record["id"], "exact": result.plate == record["truth"],
                     "wrong_characters": min(edit_distance(record["truth"], result.plate),
                                             len(record["truth"])),
                     "characters": len(record["truth"]),
                     "confirmed": result.status == "confirmed"})
    return {
        "plates": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "wrong_characters": sum(r["wrong_characters"] for r in rows),
        "characters": sum(r["characters"] for r in rows),
        "confirmed": sum(r["confirmed"] for r in rows),
        "confirmed_wrong": sum(r["confirmed"] and not r["exact"] for r in rows),
        "single_pictures_exact": crops_exact, "single_pictures": crops,
        "rows": rows,
    }


def verdict(old: dict, new: dict) -> tuple[bool, list[str]]:
    """Whether the new reader may replace the old one on this set, and why not."""
    reasons = []
    if new["confirmed_wrong"] > old["confirmed_wrong"]:
        reasons.append("it confirms more wrong plates")
    if new["exact"] <= old["exact"]:
        reasons.append("it does not read more plates exactly")
    if new["wrong_characters"] > old["wrong_characters"]:
        reasons.append("it gets more characters wrong")
    lost = {r["id"] for r in old["rows"] if r["exact"]} - {r["id"] for r in new["rows"] if r["exact"]}
    if lost:
        reasons.append(f"it now misses {len(lost)} plate(s) the old reader got right (check them)")
    # Losing some plates is worth a look, but does not alone block a better reader.
    blocking = [r for r in reasons if not r.startswith("it now misses")]
    return not blocking, reasons


def show(name: str, r: dict) -> str:
    return (f"{name:34} exact {r['exact']:3}/{r['plates']} | wrong characters "
            f"{r['wrong_characters']:3}/{r['characters']} | confirmed {r['confirmed']:3}, wrong "
            f"{r['confirmed_wrong']} | single pictures exact {r['single_pictures_exact']}/"
            f"{r['single_pictures']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare plate readers on real labelled crops.")
    parser.add_argument("--reader", type=Path, action="append", required=True)
    parser.add_argument("--truth", type=Path, default=Path("data/dev_plates/truth.json"))
    args = parser.parse_args(argv)
    try:
        records = load_truth(args.truth)
        results = []
        for path in args.reader:
            if not path.is_file():
                raise EvalError(f"no reader file at {path}")
            results.append(evaluate(OnnxPlateReader(path), records))
            print(show(path.name, results[-1]))
    except (EvalError, OSError, ValueError, KeyError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    for path, result in zip(args.reader[1:], results[1:]):
        better, reasons = verdict(results[0], result)
        print(f"\n{path.name}: {'better on this set' if better else 'KEEP THE OLD READER'}"
              + "".join(f"\n  - {r}" for r in reasons))
    print(f"\n{len(records)} plates. A set this small cannot prove a reader is better in general, and "
          "a development set is not a test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
