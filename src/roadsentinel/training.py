"""Helpers for training the plate reader on another machine.

    python -m roadsentinel.training bundle --out runs/rs-training-code.zip

The bundle holds only the code the training notebook needs: no pictures, plates or models.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import zipfile
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import synth
from .manifest import file_sha256
from .metrics import edit_distance

SOURCE = Path(__file__).parent
BUNDLE_FILES = ("__init__.py", "detect.py", "manifest.py", "metrics.py", "plate_glyphs.py",
                "plate_models.py", "plates.py", "synth.py", "training.py")


def bundle(out: Path) -> str:
    """Zip the listed source files and return the zip's SHA-256."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in BUNDLE_FILES:
            archive.write(SOURCE / name, f"roadsentinel/{name}")
    return file_sha256(out)


def _shard(job: tuple[str, int, int]) -> None:
    folder, count, seed = job
    synth.generate(Path(folder), count, seed)


def make_pieces_dataset(out: Path, plates: int, seed: int = 100, shards: int = 4,
                        workers: int = 1) -> dict[str, int]:
    """Generate plates in several folders and join their PIECE tables into train.csv and val.csv.

    Pieces are what the app shows its reader, so they are what the reader should learn.
    """
    if plates < shards:
        raise synth.SynthError("ask for at least one plate per shard")
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(out / f"shard-{i}"), plates // shards + (i < plates % shards), seed + i)
            for i in range(shards)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_shard, jobs))
    else:
        for job in jobs:
            _shard(job)
    counts = {}
    for split in ("train", "val"):
        rows = []
        for folder, _, _ in jobs:
            with open(Path(folder) / f"pieces_{split}.csv", newline="", encoding="utf-8") as handle:
                rows += [(f"{Path(folder).name}/{r['image_path']}", r["plate_text"])
                         for r in csv.DictReader(handle)]
        with open(out / f"{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("image_path", "plate_text"))
            writer.writerows(rows)
        counts[split] = len(rows)
    return counts


def score_texts(truth: Sequence[str], read: Sequence[str]) -> dict:
    if len(truth) != len(read) or not truth:
        raise ValueError("need one reading for each of at least one plate")
    wrong = sum(min(edit_distance(t, r), len(t)) for t, r in zip(truth, read))
    return {"images": len(truth),
            "exact": sum(t == r for t, r in zip(truth, read)) / len(truth),
            "wrong_characters": wrong / sum(len(t) for t in truth)}


def decode(probabilities, alphabet: str, pad: str = "_") -> list[str]:
    """(batch, slots, alphabet) to text, dropping trailing empty slots."""
    return ["".join(alphabet[i] for i in row).rstrip(pad)
            for row in probabilities.argmax(axis=-1)]


def agreement(a: Sequence[str], b: Sequence[str]) -> float:
    """Share of readings two copies of one model agree on."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty lists")
    return sum(x == y for x, y in zip(a, b)) / len(a)


def require_same_model(published: Sequence[str], loaded: Sequence[str],
                       say: Callable[[str], None] = print, minimum: float = 0.99) -> None:
    """Stop unless the weights loaded for training behave like the published reader.

    The training command skips weights that do not fit without raising, so this is checked first.
    """
    share = agreement(published, loaded)
    say(f"loaded weights agree with the published reader on {100 * share:.1f}% of {len(published)}")
    if share < minimum:
        raise RuntimeError("STOP: the starting weights did not load properly. Do not train.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare plate-reader training.")
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("bundle", help="zip the code the notebook needs")
    pack.add_argument("--out", type=Path, default=Path("runs/rs-training-code.zip"))
    args = parser.parse_args(argv)
    try:
        digest = bundle(args.out)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"wrote {args.out} ({args.out.stat().st_size / 1000:.0f} kB)\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
