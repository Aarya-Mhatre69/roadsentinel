import io
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from synthetic import FPS, ColourDetector, write_video

from roadsentinel import jobs as jobs_module
from roadsentinel import video
from roadsentinel.app import create_app
from roadsentinel.detect import DFineOnnx, Detection, ModelError, decode, pick_outputs, preprocess
from roadsentinel.jobs import JobError, JobManager
from roadsentinel.pipeline import analyse
from roadsentinel.track import Tracker, iou

HEAD = {"X-RoadSentinel": "1"}


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "clip.webm"
    write_video(path)
    return path


# ---- detector adapter ----

def logits_for(*rows):
    logits = np.full((len(rows), 80), -10.0, np.float32)
    for query, (class_id, value) in enumerate(rows):
        logits[query, class_id] = value
    return logits


def test_preprocess_is_rgb_unit_range():
    image = np.zeros((100, 200, 3), np.uint8)
    image[..., 0] = 255  # blue in BGR
    tensor = preprocess(image)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert tensor[0, 2].min() == 1.0 and tensor[0, 0].max() == 0.0


def test_decode_scales_filters_and_clips():
    logits = logits_for((2, 3.0), (4, 3.0), (3, -9.0), (0, 2.0))
    boxes = np.array([[.5, .5, .2, .4], [.5, .5, .2, .2], [.5, .5, .2, .2], [.0, .5, .2, .2]])
    found = decode(logits, boxes, 1000, 500, 0.5)
    assert [d.label for d in found] == ["car", "person"]  # aeroplane and weak score dropped
    assert found[0].box == pytest.approx((400, 150, 600, 350))
    assert found[1].box[0] == 0  # clipped at the edge


def test_outputs_are_found_by_shape_in_either_order():
    logits, boxes = np.zeros((1, 300, 80)), np.zeros((1, 300, 4))
    assert pick_outputs([boxes, logits])[0].shape == (300, 80)
    with pytest.raises(ModelError):
        pick_outputs([np.zeros((1, 300, 81)), boxes])


def test_onnx_adapter_with_a_stand_in_session(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"not a real model")

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="pixel_values")]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, _, feed):
            assert list(feed) == ["pixel_values"]
            return [logits_for((3, 4.0))[None], np.array([[[.5, .5, .5, .5]]])]

    detector = DFineOnnx(model, session=Session())
    [found] = detector.detect(np.zeros((200, 400, 3), np.uint8))
    assert (found.label, found.box) == ("motorcycle", (100.0, 50.0, 300.0, 150.0))
    assert detector.device == "CPU" and len(detector.fingerprint) == 64


# ---- tracker ----

def det(x, label="car", score=0.9, y=0):
    return Detection((x, y, x + 100, y + 60), label, score)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def run(tracker, steps):
    return [[t.id for t, _ in tracker.update(dets, i * 0.1)] for i, dets in enumerate(steps)]


def test_track_needs_three_hits_and_keeps_its_id():
    ids = run(Tracker(), [[det(x)] for x in (0, 20, 40, 60, 80)])
    assert ids == [[], [], [1], [1], [1]]


def test_weak_detection_keeps_a_track_but_never_starts_one():
    assert run(Tracker(), [[det(0, score=0.3)]] * 5) == [[]] * 5
    ids = run(Tracker(), [[det(0)], [det(20)], [det(40, score=0.3)], [det(60)]])
    assert ids[2:] == [[1], [1]]


def test_survives_a_short_gap_using_motion():
    steps = [[det(x)] for x in (0, 40, 80, 120)] + [[], [], [det(240)]]
    assert run(Tracker(), steps)[-1] == [1]


def test_long_gap_starts_a_new_track():
    tracker = Tracker()
    run(tracker, [[det(0)]] * 3)
    for time in (5.0, 5.1, 5.2):
        found = tracker.update([det(0)], time)
    assert [t.id for t, _ in found] == [2]


def test_label_flicker_within_vehicle_group_but_not_across():
    tracker = Tracker()
    run(tracker, [[det(0, "car")], [det(0, "truck", 0.55)], [det(0, "car")]])
    assert len(tracker.tracks) == 1 and tracker.tracks[0].label == "car"
    tracker.update([det(0, "person")], 0.3)
    assert len(tracker.tracks) == 2


def test_crossing_objects_keep_their_ids():
    tracker = Tracker()
    for i in range(12):
        found = tracker.update([det(40 * i, y=0), det(440 - 40 * i, y=45)], i * 0.1)
    positions = {t.id: d.box[1] for t, d in found}
    assert positions == {1: 0, 2: 45}


# ---- video and pipeline ----

def test_probe_and_stride(clip):
    info = video.probe(clip)
    assert (info.width, info.height) == (640, 360)
    assert [f.index for f in video.frames(clip, 25)] == [0, 25, 50]


def test_probe_rejects_non_video(tmp_path):
    path = tmp_path / "fake.mp4"
    path.write_text("hello")
    with pytest.raises(video.VideoError):
        video.probe(path)


def test_timestamp_report():
    even = [(i, i / FPS) for i in range(50)]
    assert video.timestamp_report(even)["regular"] is True
    assert video.timestamp_report(even[:2])["regular"] is False
    assert video.timestamp_report(even + [(50, 0.0)])["regular"] is False
    jittery = [(i, i / FPS + (0.03 if i % 3 == 0 else 0)) for i in range(50)]
    assert video.timestamp_report(jittery)["regular"] is False


def test_pipeline_follows_two_objects(clip, tmp_path):
    result = analyse(clip, ColourDetector(), tmp_path, stride=2)
    assert sorted(v["type"] for v in result["vehicles"]) == ["car", "motorcycle"]
    assert [v["id"] for v in result["vehicles"]] == ["V001", "V002"]
    assert result["counts"]["vehicles"] == 2
    assert result["counts"]["plates"]["no_reader"] == 2 and result["plate_models"] is None
    assert result["frames_processed"] == 30
    assert result["timestamps"]["regular"] is True
    assert all((tmp_path / v["snapshot"]).stat().st_size > 0 for v in result["vehicles"])


# ---- jobs and API ----

@pytest.fixture
def manager(tmp_path):
    return JobManager(tmp_path / "jobs", ColourDetector)


def upload(client, data, name="clip.webm", headers=HEAD):
    return client.post("/api/videos", headers=headers, files={"file": (name, data)},
                       data={"stride": "2"})


def test_upload_analyse_fetch_delete(clip, manager):
    client = TestClient(create_app(jobs=manager))
    job = upload(client, clip.read_bytes(), name="..\\..\\evil.webm").json()
    manager.wait()
    assert client.get("/api/videos").json()["videos"][0]["state"] == "done"
    assert (manager.root / job["id"] / "video.webm").is_file()  # name not taken from upload
    vehicle = client.get(f"/api/videos/{job['id']}/result").json()["vehicles"][0]
    image = client.get(f"/api/videos/{job['id']}/images/{vehicle['snapshot']}")
    assert image.headers["content-type"] == "image/jpeg"
    partial = client.get(f"/api/videos/{job['id']}/file", headers={"Range": "bytes=0-99"})
    assert partial.status_code == 206  # needed for seeking
    assert client.delete(f"/api/videos/{job['id']}").status_code == 403
    assert client.delete(f"/api/videos/{job['id']}", headers=HEAD).status_code == 200
    assert not (manager.root / job["id"]).exists()
    assert client.get(f"/api/videos/{job['id']}/result").status_code == 404


@pytest.mark.parametrize("name,data", [("a.txt", b"x"), ("a.mp4", b"not video"), ("a.mp4", b"")])
def test_bad_uploads_leave_nothing_behind(manager, name, data):
    response = upload(TestClient(create_app(jobs=manager)), data, name)
    assert response.status_code == 400
    assert not list(manager.root.glob("*")) and manager.list() == []


def test_upload_needs_app_header(clip, manager):
    response = upload(TestClient(create_app(jobs=manager)), clip.read_bytes(), headers={})
    assert response.status_code == 403 and manager.list() == []


def test_size_limit(clip, manager, monkeypatch):
    monkeypatch.setattr(jobs_module, "MAX_BYTES", 100)
    with pytest.raises(JobError, match="larger"):
        manager.submit("a.webm", io.BytesIO(clip.read_bytes()), 1)
    assert not list(manager.root.glob("*"))


def test_without_a_model_uploads_are_refused(tmp_path):
    client = TestClient(create_app(jobs=JobManager(tmp_path, None, "model missing")))
    assert client.get("/api/videos").json()["ready"] is False
    response = upload(client, b"x")
    assert response.status_code == 400 and response.json()["detail"] == "model missing"


def test_detector_failure_is_recorded(clip, tmp_path):
    def broken():
        raise ModelError("unexpected model outputs")

    manager = JobManager(tmp_path, broken)
    job = manager.submit("a.webm", io.BytesIO(clip.read_bytes()), 1)
    manager.wait()
    assert manager.get(job["id"])["state"] == "failed"
    assert "unexpected model outputs" in manager.get(job["id"])["error"]


def test_cancel_while_running_removes_files(clip, tmp_path):
    started, release = threading.Event(), threading.Event()

    class Slow(ColourDetector):
        def detect(self, image):
            started.set()
            release.wait(5)
            return []

    manager = JobManager(tmp_path, Slow)
    job = manager.submit("a.webm", io.BytesIO(clip.read_bytes()), 1)
    assert started.wait(5)
    manager.delete(job["id"])
    release.set()
    manager.wait()
    assert manager.list() == [] and not (tmp_path / job["id"]).exists()


def test_finished_jobs_survive_a_restart(clip, manager):
    job = manager.submit("a.webm", io.BytesIO(clip.read_bytes()), 2)
    manager.wait()
    again = JobManager(manager.root, ColourDetector)
    assert again.get(job["id"])["state"] == "done" and again.result(job["id"])["vehicles"]
