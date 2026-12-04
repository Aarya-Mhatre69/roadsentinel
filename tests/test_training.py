"""Training helpers, the notebook and the reader comparison. No training library or model."""

import ast
import csv
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from roadsentinel import reader_eval, sources, synth, training

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "cloud" / "train_plate_reader.ipynb"


def code_cells():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def python_only(cell: str) -> str:
    """Drop shell lines (and their continuations) so the rest can be parsed."""
    kept, continuing = [], False
    for line in cell.splitlines():
        if continuing or line.lstrip().startswith(("!", "%")):
            continuing = line.rstrip().endswith("\\")
            continue
        kept.append(line)
    return "\n".join(kept)


def test_every_notebook_cell_is_valid_python():
    for number, cell in enumerate(code_cells()):
        ast.parse(python_only(cell), filename=f"cell {number}")


def test_notebook_has_no_saved_output_and_starts_in_quick_trial():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    assert all(not c.get("outputs") for c in cells)
    assert "QUICK_TRIAL = True " in code_cells()[0]


def test_notebook_checks_the_loaded_weights_before_training():
    text = "\n".join(code_cells())
    assert text.index("require_same_model(") < text.index("!fast-plate-ocr train")


def test_notebook_uses_only_options_the_released_commands_have():
    # Read from fast-plate-ocr's source at tag v1.1.0.
    known = {
        "train": {"--model-config-file", "--plate-config-file", "--annotations", "--val-annotations",
                  "--weights-path", "--validate-dataset", "--epochs", "--batch-size", "--lr",
                  "--early-stopping-patience", "--output-dir", "--seed"},
        "export": {"--model", "--format", "--plate-config-file", "--save-dir"},
        "validate-dataset": {"--annotations-file", "--plate-config-file"},
    }
    seen = set()
    for cell in code_cells():
        joined = cell.replace("\\\n", " ")
        for line in joined.splitlines():
            if line.startswith("!fast-plate-ocr "):
                command = line.split()[1]
                seen.add(command)
                assert {w for w in line.split() if w.startswith("--")} <= known[command], line
    assert seen == set(known)


def test_notebook_hashes_match_the_pinned_catalogue():
    pinned = next(f for s in sources.load()["sources"] if s["id"] == "fast-plate-ocr"
                  for f in s["files"])
    text = "\n".join(code_cells())
    assert f'"cct_s_v2_global.onnx": ({pinned["bytes"]}, "{pinned["sha256"]}")' in text
    assert text.count('"cct_s_v2_global.onnx": (') == 1


def test_bundle_has_only_code_and_works_by_itself(tmp_path):
    digest = training.bundle(tmp_path / "code.zip")
    assert len(digest) == 64
    with zipfile.ZipFile(tmp_path / "code.zip") as archive:
        assert sorted(archive.namelist()) == sorted(f"roadsentinel/{n}" for n in training.BUNDLE_FILES)
        archive.extractall(tmp_path / "code")
    # A fresh interpreter that can see only the unpacked bundle, as the cloud machine will.
    script = ("import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
              "from roadsentinel import training, plate_models; "
              "print(training.__file__); "
              "print(training.make_pieces_dataset(Path(sys.argv[2]), 12, shards=3))")
    run = subprocess.run([sys.executable, "-I", "-c", script, str(tmp_path / "code"),
                          str(tmp_path / "data")], capture_output=True, text=True, timeout=200,
                         cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert str(tmp_path / "code") in run.stdout.splitlines()[0]


def test_joined_tables_point_at_real_pictures(tmp_path):
    counts = training.make_pieces_dataset(tmp_path, 20, shards=3)
    assert counts["train"] + counts["val"] == 40
    seen = []
    for split in ("train", "val"):
        with open(tmp_path / f"{split}.csv", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                assert (tmp_path / row["image_path"]).is_file() and row["plate_text"]
                seen.append(row["image_path"])
    assert len(seen) == len(set(seen))


def test_decode_and_scores():
    alphabet = "AB_"
    probabilities = np.eye(3)[[[0, 1, 2, 2], [1, 2, 0, 2]]]
    assert training.decode(probabilities, alphabet) == ["AB", "B_A"]
    result = training.score_texts(["AB12", "XY34"], ["AB12", "XY39"])
    assert result["exact"] == 0.5 and result["wrong_characters"] == pytest.approx(1 / 8)


def test_weight_gate_stops_when_the_readings_differ():
    said = []
    training.require_same_model(["AB"] * 100, ["AB"] * 100, said.append)
    with pytest.raises(RuntimeError, match="Do not train"):
        training.require_same_model(["AB"] * 100, ["AB"] * 98 + ["XX"] * 2, said.append)


# ---- comparing readers ----

def result(exact_ids, confirmed_wrong=0, wrong=10):
    return {"exact": len(exact_ids), "confirmed_wrong": confirmed_wrong, "wrong_characters": wrong,
            "rows": [{"id": i, "exact": i in exact_ids} for i in "abcdef"]}


def test_a_reader_that_confirms_more_wrong_plates_is_never_better():
    better, reasons = reader_eval.verdict(result("a"), result("abcde", confirmed_wrong=1, wrong=1))
    assert not better and any("confirms more wrong" in r for r in reasons)


@pytest.mark.parametrize("new", [result("b"), result("abc", wrong=11)])
def test_no_gain_or_more_wrong_characters_keeps_the_old_reader(new):
    assert not reader_eval.verdict(result("a", wrong=10), new)[0]


def test_a_better_reader_still_reports_plates_it_lost():
    better, reasons = reader_eval.verdict(result("a"), result("bcd", wrong=5))
    assert better and any("misses 1 plate" in r for r in reasons)


class Fixed:
    def __init__(self, first, second):
        self.parts, self.turn = (first, second), 0

    def read(self, image):
        self.turn += 1
        return tuple({c: 0.98} for c in self.parts[(self.turn - 1) % 2])


def test_evaluate_reads_in_two_pieces_and_votes(tmp_path):
    (tmp_path / "crops").mkdir()
    cv2.imwrite(str(tmp_path / "crops" / "a.png"), np.full((30, 140, 3), 200, np.uint8))
    truth = {"records": [{"id": "v1", "truth": "DL1AB1234",
                          "reads": [{"crop": "a.png", "frame": f, "quality": 0.9} for f in (0, 9, 18)]}]}
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    records = reader_eval.load_truth(tmp_path / "truth.json")
    good = reader_eval.evaluate(Fixed("DL1A", "B1234"), records)
    assert (good["exact"], good["confirmed"], good["confirmed_wrong"]) == (1, 1, 0)
    bad = reader_eval.evaluate(Fixed("DL1A", "B1235"), records)
    assert (bad["exact"], bad["confirmed_wrong"], bad["wrong_characters"]) == (0, 1, 1)


@pytest.mark.parametrize("records", [[], [{"id": "x", "truth": "not a plate", "reads": []}],
                                     [{"id": "x", "truth": "DL1AB1234",
                                       "reads": [{"crop": "missing.png"}]}]])
def test_bad_truth_files_are_refused(tmp_path, records):
    (tmp_path / "truth.json").write_text(json.dumps({"records": records}))
    with pytest.raises(reader_eval.EvalError):
        reader_eval.load_truth(tmp_path / "truth.json")
