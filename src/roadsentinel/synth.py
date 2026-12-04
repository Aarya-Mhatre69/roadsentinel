"""Synthetic Indian number plates with known text, for training a plate reader.

    python -m roadsentinel.synth --out data/synthetic/v1 --count 2000 --seed 1

Two kinds of image are written: whole plate crops, and the two PIECES the app actually shows its
reader (two rows, or left and right halves), each with the text visible in it.

Plate numbers are random, so one may by chance match a real registration. Nothing here is a
photograph. Use these for training and validation only: a test set must be real.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from . import __version__, manifest, plate_glyphs
from .plate_models import TWO_LINE_ASPECT, column_split, row_split
from .plates import STATE_CODES, match_format

VERSION = 1
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"        # series letters
CODES = sorted(STATE_CODES - {"XX"})
BUILTIN = "builtin"
# Fonts that ship with common Python packages under the Bitstream Vera / DejaVu licence.
PACKAGE_FONTS = (("matplotlib", "mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"),
                 ("matplotlib", "mpl-data/fonts/ttf/DejaVuSans.ttf"),
                 ("reportlab", "fonts/VeraBd.ttf"))
STYLES = (  # name, weight, background BGR, ink BGR
    ("private", 70, (235, 238, 238), (25, 22, 22)),
    ("commercial", 22, (25, 185, 235), (20, 20, 25)),
    ("electric", 5, (85, 140, 25), (240, 245, 240)),
    ("rental", 3, (22, 22, 22), (30, 200, 235)),
)
MIN_FREE_BYTES = 500_000_000
MAX_COUNT = 200_000


class SynthError(Exception):
    pass


def random_plate(rng: random.Random) -> str:
    if rng.random() < 0.04:
        return (f"{rng.randint(21, 29)}BH{rng.randint(0, 9999):04}"
                + "".join(rng.choices(LETTERS, k=rng.choice((1, 2)))))
    # Half from the codes common around Delhi, half from all, so every code appears.
    code = rng.choice(("DL", "UP", "HR")) if rng.random() < 0.5 else rng.choice(CODES)
    district = str(rng.randint(1, 99)) if rng.random() < 0.75 else str(rng.randint(1, 9))
    series = "".join(rng.choices(LETTERS, k=rng.choice((1, 2, 2, 3))))
    return f"{code}{district}{series}{rng.randint(0, 9999):04}"


def split_rows(text: str, rng: random.Random) -> tuple[str, str]:
    """Where a two-row plate breaks: after the district, or part way into the series letters."""
    if text[2:4] == "BH":
        return text[:4], text[4:]
    letters_from = next(i for i in range(2, len(text)) if text[i].isalpha())
    letters_to = len(text) - 4
    cut = rng.randint(letters_from, letters_to)
    return text[:cut], text[cut:]


def groups(row: str) -> set[int]:
    """Positions after which a plate often leaves a wider space (between letters and digits)."""
    return {i for i in range(len(row) - 1) if row[i].isalpha() != row[i + 1].isalpha()}


def available_fonts() -> list[str]:
    found = [BUILTIN]
    for package, relative in PACKAGE_FONTS:
        spec = importlib.util.find_spec(package)
        if spec and spec.origin:
            path = Path(spec.origin).parent / relative
            if path.is_file():
                found.append(str(path))
    return found


def _glyph(char: str, font: str, height: int, rng_values: dict) -> np.ndarray:
    """A tight mask of one character, `height` pixels tall."""
    width = max(4, int(height * rng_values["narrow"]))
    thickness = max(2, int(height * rng_values["stroke"]))
    if font == BUILTIN:
        mask = plate_glyphs.draw(char, height, width, thickness)
    else:
        from PIL import Image, ImageDraw, ImageFont

        face = ImageFont.truetype(font, int(height * 1.4))
        canvas = Image.new("L", (height * 3, height * 3), 0)
        ImageDraw.Draw(canvas).text((height, height // 2), char, font=face, fill=255)
        mask = np.array(canvas)
    ys, xs = np.nonzero(mask > 40)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if font != BUILTIN:  # squeeze to plate proportions; "1" and "I" stay thinner
        natural = mask.shape[1] / mask.shape[0]
        target = int(height * rng_values["narrow"] * min(1.25, natural / 0.72))
        mask = cv2.resize(mask, (max(3, target), height), interpolation=cv2.INTER_AREA)
    return cv2.resize(mask, (mask.shape[1], height), interpolation=cv2.INTER_AREA)


def _blend(image: np.ndarray, mask: np.ndarray, x: int, y: int, colour) -> None:
    h, w = mask.shape
    region = image[y:y + h, x:x + w]
    alpha = mask[: region.shape[0], : region.shape[1], None].astype(np.float32) / 255
    region[:] = (region * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)


def render(text: str, two_rows: bool, font: str, rng: random.Random):
    """A flat, clean plate. Returns the image and one (row, quad) per character."""
    style = rng.choices(STYLES, weights=[s[1] for s in STYLES])[0]
    _, _, background, ink = style
    shade = rng.uniform(0.88, 1.06)
    background = tuple(int(min(255, c * shade)) for c in background)
    look = {"narrow": rng.uniform(0.46, 0.66), "stroke": rng.uniform(0.12, 0.19)}
    raised = rng.random() < 0.45  # embossed letters catch the light along one edge
    lift = rng.choice((-3, -2, 2, 3))
    rows = split_rows(text, rng) if two_rows else (text,)
    height = rng.randint(92, 104)
    spacing = int(height * rng.uniform(0.07, 0.17))
    wide_gap = int(height * rng.uniform(0.18, 0.55)) if rng.random() < 0.45 else spacing
    masks, widths = [], []
    for row in rows:
        row_masks = [_glyph(c, font, height, look) for c in row]
        gaps = [wide_gap if i in groups(row) else spacing for i in range(len(row) - 1)]
        masks.append((row_masks, gaps))
        widths.append(sum(m.shape[1] for m in row_masks) + sum(gaps))

    strip = int(height * rng.uniform(0.30, 0.50)) if rng.random() < 0.7 else 0
    margin_x, margin_y = int(height * rng.uniform(0.18, 0.42)), int(height * rng.uniform(0.13, 0.30))
    line_gap = int(height * rng.uniform(0.12, 0.30))
    plate_w = max(widths) + strip + 2 * margin_x
    plate_h = len(rows) * height + (len(rows) - 1) * line_gap + 2 * margin_y
    if two_rows:  # keep the shape the app treats as two rows
        plate_w = int(np.clip(plate_w, plate_h * 1.25, plate_h * 2.1))
        if max(widths) + strip + 2 * margin_x > plate_w:
            plate_w = max(widths) + strip + 2 * margin_x
    else:
        plate_w = max(plate_w, int(plate_h * 3.0))
    plate = np.full((plate_h, plate_w, 3), background, np.uint8)

    if rng.random() < 0.85:
        cv2.rectangle(plate, (3, 3), (plate_w - 4, plate_h - 4), ink, rng.randint(2, 6))
    if strip:  # the blue country strip and a round mark above it
        cx = int(strip * 0.62) + 6
        cv2.circle(plate, (cx, int(plate_h * 0.34)), max(3, strip // 5), (170, 120, 60), -1)
        size = max(8, strip // 3)
        for i, char in enumerate("IND"):
            small = plate_glyphs.draw(char, size, max(3, int(size * 0.55)), max(1, size // 6))
            _blend(plate, small, max(2, cx - int(size * 1.1)) + i * int(size * 0.75),
                   int(plate_h * 0.60), (140, 70, 25))
    if rng.random() < 0.3:
        for cx in (int(plate_w * 0.08), int(plate_w * 0.92)):
            cv2.circle(plate, (cx, int(plate_h * rng.uniform(0.12, 0.25))), max(3, height // 16),
                       (110, 110, 115), -1)

    characters = []
    left = strip + (plate_w - strip) // 2
    for row_number, ((row_masks, gaps), width) in enumerate(zip(masks, widths)):
        x = max(2, left - width // 2)
        y = margin_y + row_number * (height + line_gap)
        for i, mask in enumerate(row_masks):
            if raised:
                edge = tuple(int(c * 0.45 + 255 * 0.55) for c in background) if sum(ink) < 380                     else tuple(int(c * 0.35) for c in background)
                _blend(plate, mask, x + lift, y + lift, edge)
            _blend(plate, mask, x, y, ink)
            w = mask.shape[1]
            quad = np.array([[x, y], [x + w, y], [x + w, y + height], [x, y + height]], np.float32)
            characters.append((row_number, quad))
            x += w + (gaps[i] if i < len(gaps) else 0)
    return plate, characters


def _warp(plate, characters, rng):
    """Put the plate on a darker surround, tilted, and move the character boxes with it."""
    h, w = plate.shape[:2]
    pad = int(h * 0.6)
    if rng.random() < 0.85:  # most plates sit on a dark or neutral vehicle body
        level = rng.triangular(8, 175, 38)
        surround = tuple(int(max(0, min(255, level + rng.uniform(-14, 14)))) for _ in range(3))
    else:
        surround = tuple(rng.randint(20, 190) for _ in range(3))
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    angle = np.radians(rng.gauss(0, 3.2))
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    moved = (corners - [w / 2, h / 2]) @ turn.T + [w / 2 + pad, h / 2 + pad]
    moved += np.array([[rng.uniform(-0.035, 0.035) * w, rng.uniform(-0.07, 0.07) * h]
                       for _ in range(4)], np.float32)
    matrix = cv2.getPerspectiveTransform(corners, moved.astype(np.float32))
    image = cv2.warpPerspective(plate, matrix, (w + 2 * pad, h + 2 * pad),
                                flags=cv2.INTER_LINEAR, borderValue=surround)
    points = [(row, cv2.perspectiveTransform(q[None], matrix)[0]) for row, q in characters]
    return image, points, moved


def _degrade(image, rng):
    """Light, blur, dirt and noise at full size."""
    out = image.astype(np.float32)
    out = (out - 127) * rng.uniform(0.55, 1.15) + 127 + rng.uniform(-65, 28)
    out *= np.array([rng.uniform(0.88, 1.12) for _ in range(3)], np.float32)
    if rng.random() < 0.4:  # a shadow or glare across the plate
        ramp = np.linspace(rng.uniform(0.55, 1.0), rng.uniform(0.9, 1.25), out.shape[1])
        out *= ramp[None, :, None]
    if rng.random() < 0.45:  # uneven grime over the whole picture
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0, 1, (12, 24)).astype(np.float32)
        grime = cv2.resize(noise, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        out += grime[:, :, None] * rng.uniform(6, 20)
    out = np.clip(out, 0, 255).astype(np.uint8)
    for _ in range(rng.choice((0, 0, 0, 1, 2, 3))):  # dirt spots
        centre = (rng.randrange(out.shape[1]), rng.randrange(out.shape[0]))
        cv2.circle(out, centre, rng.randint(2, max(3, out.shape[0] // 28)),
                   tuple(rng.randint(20, 110) for _ in range(3)), -1, cv2.LINE_AA)
    return out


def sample(text: str, two_rows: bool, font: str, rng: random.Random) -> dict | None:
    """One plate crop as the app would see it. None if a character fell outside the crop."""
    plate, characters = render(text, two_rows, font, rng)
    scene, characters, corners = _warp(plate, characters, rng)
    scene = _degrade(scene, rng)

    low, high = corners.min(axis=0), corners.max(axis=0)
    size = high - low
    # The app pads the detector's box by 2% and 4%; the detector itself is a little loose or tight.
    left = low[0] - size[0] * (0.02 + rng.gauss(0, 0.018))
    right = high[0] + size[0] * (0.02 + rng.gauss(0, 0.018))
    top = low[1] - size[1] * (0.04 + rng.gauss(0, 0.025))
    bottom = high[1] + size[1] * (0.04 + rng.gauss(0, 0.025))
    left, top = max(0, int(left)), max(0, int(top))
    right, bottom = min(scene.shape[1], int(right)), min(scene.shape[0], int(bottom))
    crop = scene[top:bottom, left:right]
    aspect = crop.shape[1] / crop.shape[0]
    if (aspect < TWO_LINE_ASPECT) != two_rows:
        return None

    # Shrink to the pixel widths seen in video, then blur, add noise and compress.
    target = int(rng.triangular(56, 180, 84))
    scale = target / crop.shape[1]
    small = cv2.resize(crop, (target, max(12, round(crop.shape[0] * scale))),
                       interpolation=rng.choice((cv2.INTER_AREA, cv2.INTER_LINEAR)))
    if rng.random() < 0.75:
        small = cv2.GaussianBlur(small, (0, 0), rng.uniform(0.25, 0.95))
    if rng.random() < 0.18:  # motion
        length = rng.choice((2, 3, 4))
        kernel = np.zeros((length, length), np.float32)
        if rng.random() < 0.5:
            kernel[length // 2, :] = 1 / length
        else:
            np.fill_diagonal(kernel, 1 / length)
        small = cv2.filter2D(small, -1, kernel)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 6), small.shape)
    small = np.clip(small + noise, 0, 255).astype(np.uint8)
    ok, packed = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(38, 94)])
    small = cv2.imdecode(packed, cv2.IMREAD_COLOR)

    ratio = np.array([small.shape[1] / crop.shape[1], small.shape[0] / crop.shape[0]])
    placed = []
    for row, quad in characters:
        points = (quad - [left, top]) * ratio
        centre = points.mean(axis=0)
        if not (0 <= centre[0] < small.shape[1] and 0 <= centre[1] < small.shape[0]):
            return None
        placed.append((row, float(centre[0]), float(centre[1]),
                       float(np.ptp(points[:, 0]))))
    return {"image": small, "text": text, "two_rows": two_rows, "characters": placed}


def pieces(made: dict) -> list[tuple[np.ndarray, str]] | None:
    """The two pieces the app would read, with their text. None if the cut hits a character.

    Uses the app's own splitting functions, so training pieces match what the reader will see.
    """
    image, text, placed = made["image"], made["text"], made["characters"]
    if image.shape[0] < 12 or image.shape[1] < 24:
        return None
    if made["two_rows"]:
        cut = row_split(image)
        if any((y < cut) != (row == 0) for row, _, y, _ in placed):
            return None
        first = "".join(c for c, p in zip(text, placed) if p[0] == 0)
        return [(image[:cut], first), (image[cut:], text[len(first):])]
    cut = column_split(image)
    if any(abs(x - cut) < 0.3 * width for _, x, _, width in placed):
        return None
    count = sum(x < cut for _, x, _, _ in placed)
    if not 0 < count < len(text):
        return None
    return [(image[:, :cut], text[:count]), (image[:, cut:], text[count:])]


def generate(out: Path, count: int, seed: int, two_row_share: float = 0.45,
             val_share: float = 0.1, fonts: list[str] | None = None) -> dict:
    if not 1 <= count <= MAX_COUNT:
        raise SynthError(f"count must be between 1 and {MAX_COUNT}")
    if out.exists() and any(out.iterdir()):
        raise SynthError(f"{out} is not empty; choose a new folder")
    out.mkdir(parents=True, exist_ok=True)
    need = MIN_FREE_BYTES + count * 20_000
    if shutil.disk_usage(out).free < need:
        raise SynthError(f"not enough free space: about {need / 1e6:.0f} MB is needed")
    fonts = fonts or available_fonts()
    rng = random.Random(seed)
    for folder in ("whole", "pieces"):
        (out / folder).mkdir()
    tables = {f"{k}_{s}": [] for k in ("whole", "pieces") for s in ("train", "val")}
    rows, rejected, made_count, attempts = [], 0, 0, 0

    def save(relative: str, image: np.ndarray, split: str, plate_id: str) -> None:
        path = out / relative
        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise SynthError(f"could not write {path}")
        rows.append({
            "item_id": relative, "sha256": manifest.file_sha256(path), "source_url": "",
            "source_name": f"roadsentinel synth v{VERSION}", "creator": "generated",
            "licence": "", "licence_url": "", "collected_on": date.today().isoformat(),
            "tier": "S", "session_or_video_id": plate_id, "camera_id": "",
            "condition": "unknown", "contains_faces": "no", "contains_plates": "yes",
            "split": split, "notes": "synthetic, not a photograph"})

    while made_count < count:
        attempts += 1
        if attempts > count * 4 + 100:
            raise SynthError("too many samples were rejected; check the fonts")
        two_rows = rng.random() < two_row_share
        # Our plate-style glyphs are nearer to real plates than general fonts, so they get half.
        others = [f for f in fonts if f != BUILTIN]
        font = BUILTIN if BUILTIN in fonts and (not others or rng.random() < 0.5) else rng.choice(others)
        made = sample(random_plate(rng), two_rows, font, rng)
        parts = pieces(made) if made else None
        if parts is None:
            rejected += 1
            continue
        plate_id = f"s{seed}-{made_count:06}"
        # A plate and its pieces always share one split.
        split = "val" if rng.random() < val_share else "train"
        name = f"whole/{plate_id}.jpg"
        save(name, made["image"], split, plate_id)
        tables[f"whole_{split}"].append((name, made["text"]))
        for letter, (image, text) in zip("ab", parts):
            name = f"pieces/{plate_id}-{letter}.jpg"
            save(name, image, split, plate_id)
            tables[f"pieces_{split}"].append((name, text))
        made_count += 1

    for kind in ("whole", "pieces"):
        for split in ("train", "val"):
            with open(out / f"{kind}_{split}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(("image_path", "plate_text"))
                writer.writerows(tables[f"{kind}_{split}"])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    record = {
        "generator_version": VERSION, "code": __version__, "seed": seed, "plates": made_count,
        "rejected": rejected, "two_row_share": two_row_share, "val_share": val_share,
        "fonts": [{"font": Path(f).name if f != BUILTIN else BUILTIN,
                   "sha256": None if f == BUILTIN else manifest.file_sha256(Path(f))}
                  for f in fonts],
        "opencv": cv2.__version__, "numpy": np.__version__,
    }
    (out / "generator.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make synthetic Indian number plates.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--two-row-share", type=float, default=0.45)
    parser.add_argument("--font", action="append",
                        help="font file, or 'builtin'. Repeat for several. You are responsible "
                             "for the licence of any font you add.")
    args = parser.parse_args(argv)
    try:
        record = generate(args.out, args.count, args.seed, args.two_row_share, fonts=args.font)
    except (SynthError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"made {record['plates']} plates in {args.out} "
          f"({record['rejected']} rejected, fonts: {', '.join(f['font'] for f in record['fonts'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
