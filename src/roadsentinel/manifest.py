"""Data manifest: every dataset item is recorded before it can be used (spec section 5)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

TIERS = {"A", "B", "C", "S"}
TRAINABLE_TIERS = {"A", "S"}
SPLITS = {"train", "val", "test", "experiment", "excluded"}
RELEASE_SPLITS = {"train", "val", "test"}
CONDITIONS = {"day", "dusk", "night", "rain", "fog", "unknown"}


@dataclass(frozen=True)
class Item:
    item_id: str
    sha256: str
    source_url: str
    source_name: str
    creator: str
    licence: str
    licence_url: str
    collected_on: str
    tier: str
    session_or_video_id: str
    camera_id: str
    condition: str
    contains_faces: str
    contains_plates: str
    split: str
    notes: str = ""


FIELDS = [f.name for f in fields(Item)]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> list[Item]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in FIELDS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"manifest is missing columns: {', '.join(missing)}")
        return [Item(**{name: (row[name] or "").strip() for name in FIELDS}) for row in reader]


def _item_errors(item: Item) -> list[str]:
    errors = []
    required = ["item_id", "sha256", "source_name", "collected_on", "tier",
                "session_or_video_id", "split"]
    errors += [f"{name} is empty" for name in required if not getattr(item, name)]
    if item.sha256 and (len(item.sha256) != 64
                        or any(c not in "0123456789abcdef" for c in item.sha256.lower())):
        errors.append("sha256 is not a 64-character hex digest")
    if item.collected_on:
        try:
            date.fromisoformat(item.collected_on)
        except ValueError:
            errors.append("collected_on is not a YYYY-MM-DD date")
    if item.tier and item.tier not in TIERS:
        errors.append(f"unknown tier '{item.tier}'")
    if item.split and item.split not in SPLITS:
        errors.append(f"unknown split '{item.split}'")
    if item.condition not in CONDITIONS:
        errors.append(f"unknown condition '{item.condition}'")
    for name in ("contains_faces", "contains_plates"):
        if getattr(item, name) not in {"yes", "no", "unknown"}:
            errors.append(f"{name} must be yes, no or unknown")
    if item.tier == "A" and not (item.licence and item.licence_url and item.source_url):
        errors.append("tier A needs licence, licence_url and source_url")
    if item.tier == "C" and item.split != "excluded":
        errors.append("tier C data is not used; split must be 'excluded'")
    if item.tier == "B" and item.split in RELEASE_SPLITS:
        errors.append("tier B data is limited to 'experiment' or 'excluded'")
    return errors


def validate(items: list[Item]) -> list[str]:
    """Return every problem found. An empty list means the manifest passes."""
    errors = [f"{item.item_id or '<no id>'}: {message}"
              for item in items for message in _item_errors(item)]

    seen_ids: set[str] = set()
    for item in items:
        if item.item_id in seen_ids:
            errors.append(f"{item.item_id}: duplicate item_id")
        seen_ids.add(item.item_id)

    # Leakage: one video/session or one identical file must stay in one release split.
    for label, key in (("session", "session_or_video_id"), ("file", "sha256")):
        splits: dict[str, set[str]] = {}
        for item in items:
            value = getattr(item, key).lower()
            if value and item.split in RELEASE_SPLITS:
                splits.setdefault(value, set()).add(item.split)
        errors += [f"{label} {value}: appears in {', '.join(sorted(found))}"
                   for value, found in splits.items() if len(found) > 1]
    return errors


def training_items(items: list[Item]) -> list[Item]:
    """The only way training code should get its data. Fails closed."""
    problems = validate(items)
    if problems:
        raise ValueError("manifest failed validation:\n" + "\n".join(problems))
    return [i for i in items if i.split == "train" and i.tier in TRAINABLE_TIERS]


def fingerprint(items: list[Item], split: str = "test") -> str:
    """Stable hash of a split's contents, used to show the test set has not changed."""
    lines = sorted(f"{i.item_id}:{i.sha256.lower()}" for i in items if i.split == split)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a RoadSentinel data manifest.")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    items = load(args.manifest)
    problems = validate(items)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"FAILED: {len(problems)} problem(s) in {len(items)} item(s)", file=sys.stderr)
        return 1
    print(f"OK: {len(items)} item(s). Test set fingerprint: {fingerprint(items)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
