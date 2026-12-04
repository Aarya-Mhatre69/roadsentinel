"""Vehicles and plates end to end. The video, detector and plate models are all stand-ins."""

import csv
import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from synthetic import ColourDetector, write_video

from roadsentinel import plate_models, pipeline
from roadsentinel.app import create_app, vehicles_csv
from roadsentinel.detect import Detection, ModelError
from roadsentinel.jobs import JobManager, auto_stride

PLATE = "XX01DE4821"


def sure(text, probability=0.98):
    return tuple({c: probability} for c in text)


class FakePlateFinder:
    name, fingerprint = "stand-in plate finder", "2" * 64

    def __init__(self, share=0.8):
        self.share = share

    def find(self, image):
        height, width = image.shape[:2]
        half = self.share * width / 8  # a wide, single-row plate: four times as wide as tall
        return [((0.1 * width, 0.55 * height - half, (0.1 + self.share) * width,
                  0.55 * height + half), 0.9)]


class FakeReader:
    """Gives the first half of a plate, then the second, matching how plates are read."""

    name, fingerprint = "stand-in plate reader", "3" * 64

    def __init__(self):
        self.calls = {}

    def read(self, plate):
        blue, green, red = np.median(plate.reshape(-1, 3), axis=0)
        text = PLATE if red > green else "XX02DE1934"
        if plate.shape[0] < 12 or plate.shape[1] < 24:  # too small to be split
            return sure(text)
        turn = self.calls.get(text, 0)
        self.calls[text] = turn + 1
        return sure(text[:5] if turn % 2 == 0 else text[5:])


def engine(**finder):
    return plate_models.PlateEngine(FakePlateFinder(**finder), FakeReader())


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("plates") / "clip.webm"
    write_video(path)
    return path


def test_each_vehicle_gets_its_own_voted_plate(clip, tmp_path):
    class SmallVideo(pipeline.Settings):
        min_plate_width = 20  # the synthetic motorcycle is only 40 px wide

    result = pipeline.analyse(clip, ColourDetector(), tmp_path, plates=engine(),
                              settings=SmallVideo)
    plates = {v["type"]: v["plate"] for v in result["vehicles"]}
    assert plates["car"]["text"] == PLATE and plates["car"]["status"] == "confirmed"
    assert plates["motorcycle"]["text"] == "XX02DE1934"
    assert plates["car"]["frames_counted"] >= 3
    assert len(plates["car"]["positions"]) == len(PLATE)
    assert all((tmp_path / r["image"]).is_file() for r in plates["car"]["reads"])
    assert result["counts"]["plates"]["confirmed"] == 2


def test_a_plate_too_small_to_read_says_so(clip, tmp_path):
    result = pipeline.analyse(clip, ColourDetector(), tmp_path, plates=engine(share=0.2))
    plate = next(v for v in result["vehicles"] if v["type"] == "motorcycle")["plate"]
    assert plate["status"] == "unreadable"
    assert "at least 60 px" in plate["reasons"][0]
    assert "text" not in plate


def test_vehicles_too_small_for_a_readable_plate_are_not_searched(clip, tmp_path):
    seen = []

    class Counting(FakePlateFinder):
        def find(self, image):
            seen.append(image.shape[1])
            return super().find(image)

    plates = plate_models.PlateEngine(Counting(), FakeReader())
    result = pipeline.analyse(clip, ColourDetector(), tmp_path, plates=plates)
    smallest = pipeline.Settings.min_plate_width / pipeline.Settings.plate_share
    assert seen and min(seen) / 1.08 >= smallest - 1  # the 40 px motorcycle never reaches the finder
    plate = next(v for v in result["vehicles"] if v["type"] == "motorcycle")["plate"]
    assert plate["status"] == "unreadable" and "too small" in plate["reasons"][0]


def test_people_are_never_vehicles(clip, tmp_path):
    class WithPeople(ColourDetector):
        def detect(self, image):
            return super().detect(image) + [Detection((10, 10, 60, 200), "person", 0.99)]

    result = pipeline.analyse(clip, WithPeople(), tmp_path)
    assert sorted(result["counts"]["by_type"]) == ["car", "motorcycle"]


def record(track, first, last, plate, status="confirmed"):
    return {"track": track, "first_time": first, "last_time": last,
            "plate": {"status": status, "text": plate} if plate else None}


def sizes(groups):
    return sorted(len(g) for g in groups)


def test_same_confirmed_plate_at_different_times_is_one_vehicle():
    groups, clashes = pipeline.group_tracks([record(1, 0, 2, PLATE), record(2, 3, 5, PLATE)])
    assert sizes(groups) == [2] and clashes == []


def test_same_plate_on_two_vehicles_at_once_is_kept_apart_and_reported():
    groups, clashes = pipeline.group_tracks([record(1, 0, 4, PLATE), record(2, 3, 5, PLATE)])
    assert sizes(groups) == [1, 1] and clashes == [PLATE]


@pytest.mark.parametrize("status", ["unsure", "unreadable"])
def test_only_a_confirmed_plate_can_join_tracks(status):
    groups, _ = pipeline.group_tracks([record(1, 0, 2, PLATE, status), record(2, 3, 5, PLATE, status)])
    assert sizes(groups) == [1, 1]


@pytest.mark.parametrize("last, word", [
    ((0, 0, 50, 50), "moving away"), ((0, 0, 200, 200), "coming closer"),
    ((400, 0, 500, 100), "left to right"), ((10, 0, 110, 100), "little change in view"),
])
def test_movement(last, word):
    assert pipeline.movement((0, 0, 100, 100), last, 1000) == word


@pytest.mark.parametrize("fps, stride", [(59.94, 6), (30.0, 3), (10.0, 1), (240.0, 10), (0.0, 2)])
def test_automatic_stride(fps, stride):
    assert auto_stride(fps) == stride


# ---- API ----

def test_api_serves_vehicles_images_and_csv(clip, tmp_path):
    manager = JobManager(tmp_path, ColourDetector, load_plates=engine)
    with open(clip, "rb") as handle:
        job = manager.submit("=cmd.webm", handle, 1)
    manager.wait()
    client = TestClient(create_app(jobs=manager))
    assert client.get("/api/videos").json()["plates_ready"] is True
    base = f"/api/videos/{job['id']}"
    result = client.get(f"{base}/result").json()
    plate = result["vehicles"][0]["plate"]
    assert client.get(f"{base}/images/{plate['reads'][0]['image']}").status_code == 200
    assert client.get(f"{base}/images/job.json").status_code == 404
    rows = list(csv.DictReader(io.StringIO(client.get(f"{base}/vehicles.csv").text)))
    # At the normal size limit the small motorcycle's plate is not read.
    assert {(r["plate"], r["plate_status"]) for r in rows} == {
        (PLATE, "confirmed"), ("", "unreadable")}


def test_result_from_an_older_version_is_not_shown(clip, tmp_path):
    manager = JobManager(tmp_path, ColourDetector)
    with open(clip, "rb") as handle:
        job = manager.submit("a.webm", handle, 2)
    manager.wait()
    (tmp_path / job["id"] / "result.json").write_text('{"tracks": []}')
    response = TestClient(create_app(jobs=manager)).get(f"/api/videos/{job['id']}/result")
    assert response.status_code == 409 and "older version" in response.json()["detail"]


def test_csv_cells_cannot_start_a_formula():
    vehicle = {"id": "V001", "type": "=1+1", "first_time": 0, "last_time": 1, "movement": "@x",
               "plate": None, "notes": ["-2"]}
    [row] = list(csv.DictReader(io.StringIO(vehicles_csv({"vehicles": [vehicle]}))))
    assert row["type"] == "'=1+1" and row["movement"] == "'@x" and row["notes"] == "'-2"


# ---- ONNX adapters, with stand-in sessions ----

class Session:
    def __init__(self, outputs, shape=(1, 3, 640, 640)):
        self.outputs, self.shape, self.fed = outputs, shape, None

    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=list(self.shape))]

    def run(self, _, feed):
        self.fed = feed["x"]
        return self.outputs


def test_plate_boxes_are_mapped_back_through_the_padding(tmp_path):
    # A 320x160 image is scaled by 2 to 640x320 and padded by 160 above and below.
    output = np.array([[0, 100, 260, 300, 360, 0, 0.9], [0, 0, 0, 50, 50, 0, 0.1]], np.float32)
    session = Session([output])
    found = plate_models.OnnxPlateDetector(tmp_path / "d.onnx", session=session).find(
        np.zeros((160, 320, 3), np.uint8))
    assert len(found) == 1  # the weak box is dropped
    assert found[0][0] == pytest.approx((50, 50, 150, 100))
    assert session.fed.shape == (1, 3, 640, 640) and session.fed.max() <= 1


def test_wrong_detector_output_is_an_error(tmp_path):
    session = Session([np.zeros((1, 100, 85), np.float32)])
    with pytest.raises(ModelError):
        plate_models.OnnxPlateDetector(tmp_path / "d.onnx", session=session).find(
            np.zeros((64, 64, 3), np.uint8))


def one_hot(text):
    out = np.zeros((1, plate_models.SLOTS, len(plate_models.ALPHABET)), np.float32)
    for slot, char in enumerate(text.ljust(plate_models.SLOTS, "_")):
        out[0, slot, plate_models.ALPHABET.index(char)] = 1
    return out


@pytest.mark.parametrize("flat", [False, True])
def test_reader_drops_empty_slots(tmp_path, flat):
    output = one_hot("XX01DE48")
    session = Session([output.reshape(1, -1) if flat else output, np.zeros((1, 66), np.float32)])
    chars = plate_models.OnnxPlateReader(tmp_path / "r.onnx", session=session).read(
        np.zeros((40, 120, 3), np.uint8))
    assert "".join(max(p, key=p.get) for p in chars) == "XX01DE48"
    assert session.fed.shape == (1, 64, 128, 3) and session.fed.dtype == np.uint8


@pytest.mark.parametrize("output", [np.full((1, 370), 3.0), np.zeros((1, 100))])
def test_reader_rejects_unexpected_output(tmp_path, output):
    with pytest.raises(ModelError):
        plate_models.OnnxPlateReader(tmp_path / "r.onnx", session=Session([output])).read(
            np.zeros((40, 120, 3), np.uint8))


def test_missing_plate_models_are_named(tmp_path):
    ready, why = plate_models.plate_engine_status(tmp_path)
    assert not ready and "cct_s_v2_global.onnx" in why and "without plates" in why


def test_pair_of_readers_is_used_only_when_both_are_installed(tmp_path):
    (tmp_path / "plates").mkdir()
    (tmp_path / "plates" / "cct_s_v1_global.onnx").write_bytes(b"x")
    assert plate_models.reader_files(tmp_path) == (plate_models.READER_FILE,)
    (tmp_path / "plates" / "cct_xs_v2_global.onnx").write_bytes(b"x")
    assert plate_models.reader_files(tmp_path) == plate_models.READER_FILES


def reading(text, p=0.9):
    return tuple({c: p, "0": 1 - p} if c != "0" else {c: p, "O": 1 - p} for c in text)


def test_average_readings_gives_one_reading_and_averages_probabilities():
    out = plate_models.average_readings([reading("AB12", 0.9), reading("AB12", 0.5)])
    assert len(out) == 4 and abs(out[0]["A"] - 0.7) < 1e-9


def test_average_readings_prefers_the_length_with_more_confidence_and_skips_empty():
    out = plate_models.average_readings(
        [reading("AB12", 0.95), reading("AB1", 0.3), reading("AB12", 0.9), ()])
    assert len(out) == 4
    assert plate_models.average_readings([(), ()]) == ()


def test_ensemble_reader_combines_and_fingerprints_all_readers():
    class Fixed:
        def __init__(self, name, text):
            self.name, self.fingerprint, self._text = name, name * 4, text

        def read(self, plate):
            return reading(self._text)

    ensemble = plate_models.EnsembleReader([Fixed("a", "KA01"), Fixed("b", "KA01")])
    assert len(ensemble.read(None)) == 4 and "a" in ensemble.name and "b" in ensemble.name
    assert ensemble.fingerprint != Fixed("a", "").fingerprint and len(ensemble.fingerprint) == 64
    with pytest.raises(ModelError):
        plate_models.EnsembleReader([])


def two_row_image():
    """Two bands of fine detail with a plain gap at row 52 of 100."""
    image = np.full((100, 160, 3), 255, np.uint8)
    for top, bottom in ((8, 47), (58, 94)):
        image[top:bottom, ::4] = 0
    return image


class ByHeight:
    """Returns the next reading each time and records what it was shown."""

    def __init__(self, *texts):
        self.texts, self.shown, self.widths = list(texts), [], []

    def read(self, plate):
        self.shown.append(plate.shape[0])
        self.widths.append(plate.shape[1])
        return sure(self.texts.pop(0))


def test_two_row_plate_is_split_between_the_rows_and_joined():
    reader = ByHeight("XX01", "DE4821")
    chars, rows = plate_models.read_lines(reader, two_row_image(), aspect=1.6)
    assert rows == 2 and "".join(next(iter(c)) for c in chars) == PLATE
    top, bottom = reader.shown
    assert top + bottom == 100 and 47 <= top <= 58


def test_one_row_plate_is_read_as_left_and_right_halves():
    reader = ByHeight("XX01D", "E4821")
    chars, rows = plate_models.read_lines(reader, two_row_image(), aspect=4.2)
    assert rows == 1 and "".join(next(iter(c)) for c in chars) == PLATE
    assert reader.shown == [100, 100]  # both halves keep the full height
    assert sum(reader.widths) == 160 and all(64 <= w <= 96 for w in reader.widths)


def test_a_crop_too_small_to_split_is_read_whole():
    reader = ByHeight(PLATE)
    plate_models.read_lines(reader, np.zeros((10, 40, 3), np.uint8), aspect=4.0)
    assert reader.shown == [10]


@pytest.mark.parametrize("texts", [("", "DE4821"), ("XX01", "")])
def test_half_a_plate_is_never_returned_as_a_whole_one(texts):
    chars, rows = plate_models.read_lines(ByHeight(*texts), two_row_image(), aspect=1.6)
    assert chars == () and rows == 2
