"""The synthetic plate generator: text, labels, splits and safety. No model is used."""

import csv
import random
import string

import cv2
import numpy as np
import pytest

from roadsentinel import manifest, plate_glyphs, synth
from roadsentinel.plates import STATE_CODES, match_format


def read(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth") / "set"
    record = synth.generate(out, count=40, seed=5, val_share=0.25)
    return out, record


def test_random_plates_are_valid_and_never_use_the_reserved_code():
    rng = random.Random(1)
    plates = [synth.random_plate(rng) for _ in range(3000)]
    assert all(match_format(p) and len(p) <= 11 for p in plates)
    assert not any(p.startswith("XX") for p in plates)
    seen = {p[:2] for p in plates if match_format(p) == "state_series"}
    assert seen == STATE_CODES - {"XX"}


def test_two_rows_join_back_to_the_plate():
    rng = random.Random(2)
    for _ in range(500):
        plate = synth.random_plate(rng)
        top, bottom = synth.split_rows(plate, rng)
        assert top + bottom == plate and top and len(bottom) >= 4


def test_every_letter_and_digit_has_its_own_glyph():
    wanted = string.ascii_uppercase + string.digits
    assert set(plate_glyphs.GLYPHS) == set(wanted)
    drawn = {c: plate_glyphs.draw(c, 60, 34, 7) for c in wanted}
    assert all(mask.any() for mask in drawn.values())
    for a, b in ("0O", "0D", "OD", "8B", "5S", "2Z", "1I"):
        assert not np.array_equal(drawn[a], drawn[b]), (a, b)


def test_piece_texts_join_to_the_whole_plate_text(dataset):
    out, _ = dataset
    whole = {r["image_path"].split("/")[1][:-4]: r["plate_text"]
             for split in ("train", "val") for r in read(out / f"whole_{split}.csv")}
    parts: dict = {}
    for split in ("train", "val"):
        for r in read(out / f"pieces_{split}.csv"):
            stem, letter = r["image_path"].split("/")[1][:-4].rsplit("-", 1)
            parts.setdefault(stem, {})[letter] = r["plate_text"]
    assert set(parts) == set(whole) and len(whole) == 40
    assert all(p["a"] and p["b"] and p["a"] + p["b"] == whole[stem] for stem, p in parts.items())


def test_images_exist_and_are_plate_sized(dataset):
    out, _ = dataset
    for r in read(out / "whole_train.csv"):
        image = cv2.imread(str(out / r["image_path"]))
        assert image is not None and 56 <= image.shape[1] <= 180 and image.shape[0] >= 12


def test_a_plate_and_its_pieces_share_one_split(dataset):
    out, _ = dataset
    where: dict = {}
    for kind in ("whole", "pieces"):
        for split in ("train", "val"):
            for r in read(out / f"{kind}_{split}.csv"):
                stem = r["image_path"].split("/")[1][:-4]
                stem = stem.rsplit("-", 1)[0] if kind == "pieces" else stem
                where.setdefault(stem, set()).add(split)
    assert all(len(s) == 1 for s in where.values())
    assert {s for found in where.values() for s in found} == {"train", "val"}


def test_manifest_passes_and_marks_everything_synthetic_and_not_test(dataset):
    out, _ = dataset
    items = manifest.load(out / "manifest.csv")
    assert manifest.validate(items) == []
    assert len(items) == 120
    assert {i.tier for i in items} == {"S"} and {i.split for i in items} <= {"train", "val"}


def test_same_seed_gives_the_same_pictures(tmp_path, dataset):
    out, record = dataset
    again = synth.generate(tmp_path / "again", count=40, seed=5, val_share=0.25)
    assert again["rejected"] == record["rejected"]
    for name in ("whole_train.csv", "pieces_val.csv"):
        assert read(out / name) == read(tmp_path / "again" / name)
    first = read(out / "whole_train.csv")[0]["image_path"]
    assert (out / first).read_bytes() == (tmp_path / "again" / first).read_bytes()


def test_a_folder_with_files_is_never_written_into(tmp_path):
    (tmp_path / "keep.txt").write_text("mine")
    with pytest.raises(synth.SynthError, match="not empty"):
        synth.generate(tmp_path, count=1, seed=1)
    assert [p.name for p in tmp_path.iterdir()] == ["keep.txt"]


def test_low_disk_space_stops_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(synth.shutil, "disk_usage", lambda p: type("U", (), {"free": 10_000_000})())
    with pytest.raises(synth.SynthError, match="free space"):
        synth.generate(tmp_path / "out", count=10, seed=1)
    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("count", [0, synth.MAX_COUNT + 1])
def test_silly_counts_are_refused(tmp_path, count):
    with pytest.raises(synth.SynthError):
        synth.generate(tmp_path / "out", count=count, seed=1)


def test_a_cut_through_a_character_rejects_the_sample(monkeypatch):
    image = np.zeros((30, 120, 3), np.uint8)
    made = {"image": image, "text": "AB", "two_rows": False,
            "characters": [(0, 30.0, 15.0, 20.0), (0, 62.0, 15.0, 20.0)]}
    monkeypatch.setattr(synth, "column_split", lambda _: 60)
    assert synth.pieces(made) is None
    monkeypatch.setattr(synth, "column_split", lambda _: 46)
    assert [text for _, text in synth.pieces(made)] == ["A", "B"]
