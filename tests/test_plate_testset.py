import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from roadsentinel import plate_testset
from roadsentinel.app import create_app
from roadsentinel.jobs import JobManager
from roadsentinel.reader_eval import EvalError

HEADERS = {"X-RoadSentinel": "1"}


def fake_result(folder, vehicles):
    """vehicles: {id: [(frame, width), ...]}; writes crops whose red level encodes the frame."""
    folder.mkdir(parents=True)
    out = []
    for vid, reads in vehicles.items():
        saved = []
        for k, (frame, width) in enumerate(reads):
            name = f"plate-{vid}-{k}.jpg"
            cv2.imwrite(str(folder / name), np.full((30, 120, 3), 200, np.uint8))
            saved.append({"frame": frame, "quality": 0.8, "width": width, "image": name,
                          "text": "MODELTEXT"})
        out.append({"id": vid, "plate": {"status": "unsure", "text": "MODELTEXT", "reads": saved}})
    (folder / "result.json").write_text(json.dumps({"vehicles": out}))


@pytest.fixture
def made(tmp_path):
    fake_result(tmp_path / "r1", {"V001": [(1, 80), (2, 82), (3, 85)],   # in the development set
                                  "V002": [(5, 90), (6, 91), (7, 92)],
                                  "V003": [(9, 70), (10, 71)],          # too few crops
                                  "V004": [(1, 120), (2, 121), (4, 125)]})
    dev = tmp_path / "dev.json"
    dev.write_text(json.dumps({"records": [{"id": "clipA:V9", "truth": "XX01AB1234",
                                            "reads": [{"frame": 1, "width": 81}, {"frame": 2, "width": 83}]}]}))
    folder = tmp_path / "sets" / "t1"
    items = plate_testset.prepare([("clipA", tmp_path / "r1")], folder, dev)
    return folder, items


def test_prepare_leaves_out_development_and_short_vehicles_and_hides_model_text(made):
    folder, items = made
    sources = sorted(r["source"] for r in items["records"])
    assert sources == ["clipA:V002", "clipA:V004"] and items["left_out_development_vehicles"] == 1
    assert "MODELTEXT" not in (folder / "items.json").read_text()
    assert all((folder / "crops" / x["crop"]).is_file() for r in items["records"] for x in r["reads"])
    with pytest.raises(EvalError):
        plate_testset.prepare([], folder)  # never rebuilt in place


def test_labels_are_checked_and_saved(made):
    folder, items = made
    first = items["records"][0]["id"]
    assert plate_testset.save_label(folder, first, "read", "xx 01-ab 1234")["plate"] == "XX01AB1234"
    with pytest.raises(EvalError):
        plate_testset.save_label(folder, first, "read", "??")
    with pytest.raises(EvalError):
        plate_testset.save_label(folder, "t999", "unreadable")
    plate_testset.save_label(folder, first, "clear")
    assert plate_testset.load(folder)[1] == {}


class FixedReader:
    name, fingerprint = "fixed", "0" * 64

    def read(self, plate):
        return tuple({c: 0.99} for c in "XX01AB1234"[:5]) if plate.shape[1] < 70 else \
            tuple({c: 0.99} for c in "XX01AB1234")


def test_score_counts_exact_confirmed_and_unreadable(made):
    folder, items = made
    a, b = (r["id"] for r in items["records"])
    plate_testset.save_label(folder, a, "read", "XX01AB1234")
    plate_testset.save_label(folder, b, "unreadable")
    result = plate_testset.score(folder, FixedReader())
    assert result["labelled"] == 2 and result["human_unreadable"] == 1 and result["plates"] == 1
    assert "Exact plates" in plate_testset.report(result)
    assert 0 <= result["confirmed_precision_lower_95"] <= 1


def test_wilson_lower_bound():
    assert plate_testset.wilson_lower(0, 0) == 0
    assert 0.64 < plate_testset.wilson_lower(7, 7) < 0.66


def test_label_api(made, tmp_path):
    folder, items = made
    app = create_app(JobManager(tmp_path / "jobs", None, "none"), testsets=folder.parent)
    client = TestClient(app)
    assert client.get("/api/testsets").json()["sets"] == ["t1"]
    body = client.get("/api/testsets/t1").json()
    assert "MODELTEXT" not in json.dumps(body) and len(body["items"]) == 2
    crop = body["items"][0]["crops"][0]
    assert client.get(f"/api/testsets/t1/crops/{crop}").status_code == 200
    assert client.get("/api/testsets/t1/crops/..%2Fitems.json").status_code == 404
    item = body["items"][0]["id"]
    url = f"/api/testsets/t1/labels/{item}"
    assert client.put(url, json={"status": "read", "plate": "XX01AB1234"}).status_code == 403
    assert client.put(url, json={"status": "read", "plate": "XX01AB1234"}, headers=HEADERS).json()["plate"] == "XX01AB1234"
    assert client.put(url, json={"status": "read", "plate": "!"}, headers=HEADERS).status_code == 422
    assert client.get("/api/testsets/Bad%20Name").status_code == 404
    assert client.get("/label").status_code == 200
