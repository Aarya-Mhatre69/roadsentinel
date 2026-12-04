"""Hand-worked examples for the vehicle scorer. All boxes are invented."""

import numpy as np
import pytest

from roadsentinel import bench
from roadsentinel.detect import Detection

A, B, C = (0, 0, 10, 10), (20, 0, 30, 10), (40, 0, 50, 10)


def det(box, group="car_like", score=0.9):
    return {"box": list(box), "group": group, "score": score}


def test_overlap_of_half_shifted_boxes_is_one_third():
    value = bench.overlaps(np.array([A], float), np.array([(5, 0, 15, 10)], float))
    assert value[0, 0] == pytest.approx(1 / 3)


def test_empty_box_lists_are_allowed():
    assert bench.overlaps(np.empty((0, 4)), np.array([A], float)).shape == (0, 1)


def test_perfect_predictions_score_one():
    truth = {"a.png": [(A, "Sedan"), (B, "Bus")]}
    report = bench.score(truth, {"a.png": [det(A), det(B, "heavy", 0.8)]})
    assert report["any_vehicle"]["ap"] == pytest.approx(1)
    assert report["any_vehicle"]["recall"] == 1
    assert report["groups"]["heavy"]["ap50"] == pytest.approx(1)
    assert report["groups"]["two_wheeler"]["ap50"] is None  # no labels, so no score


def test_average_precision_by_hand():
    # Ranked: hit, miss, hit; two labels. Precision is 1 up to recall 0.5, then 2/3.
    # 51 of the 101 recall points lie in 0..0.5 and 50 above it.
    value = bench.average_precision([(0.9, True), (0.8, False), (0.7, True)], 2)
    assert value == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)


def test_a_label_can_only_be_found_once():
    truth = {"a.png": [(A, "Sedan")]}
    result = bench.score(truth, {"a.png": [det(A), det(A, score=0.8)]})["any_vehicle"]
    assert result["precision"] == 0.5
    assert result["recall"] == 1


def test_missing_class_counts_as_a_miss_for_the_group():
    truth = {"a.png": [(A, "Three-wheeler")]}
    report = bench.score(truth, {"a.png": [det(A, "car_like")]})
    assert report["any_vehicle"]["recall"] == 1  # found as a vehicle
    assert report["groups"]["three_wheeler"]["recall"] == 0  # but not as what it is
    assert report["groups"]["car_like"]["precision"] == 0


def test_class_without_a_group_is_ignored_in_group_scores():
    truth = {"a.png": [(A, "LCV"), (B, "Sedan")]}
    report = bench.score(truth, {"a.png": [det(A), det(B)]})
    assert report["groups"]["car_like"]["precision"] == 1
    assert report["groups"]["car_like"]["labels"] == 1
    assert report["any_vehicle"]["labels"] == 2


def test_low_scores_do_not_count_at_the_operating_point():
    truth = {"a.png": [(A, "Sedan"), (C, "Sedan")]}
    result = bench.score(truth, {"a.png": [det(A), det(C, score=0.3)]})["any_vehicle"]
    assert result["recall"] == 0.5
    assert result["ap50"] == pytest.approx(1)


def test_recall_by_source_class():
    truth = {"a.png": [(A, "Three-wheeler"), (B, "Sedan")], "b.png": [(A, "Three-wheeler")]}
    report = bench.score(truth, {"a.png": [det(B)], "b.png": []})
    assert report["recall_by_source_class"]["Three-wheeler"] == {"labels": 2, "found": 0, "recall": 0}
    assert report["recall_by_source_class"]["Sedan"]["recall"] == 1


@pytest.mark.parametrize("predictions", [
    {},
    {"a.png": [], "extra.png": []},
    {"a.png": [det(A, "spaceship")]},
    {"a.png": [det(A, score=1.5)]},
])
def test_bad_results_are_refused(predictions):
    with pytest.raises(bench.BenchError):
        bench.score({"a.png": [(A, "Sedan")]}, predictions)


def labels(category="Sedan", file_name="a.png"):
    return {"categories": [{"id": 1, "name": category}],
            "images": [{"id": 7, "file_name": file_name}],
            "annotations": [{"image_id": 7, "category_id": 1, "bbox": [1, 2, 3, 4]}]}


def test_coco_boxes_become_corners():
    assert bench.load_truth(labels(), ["a.png"]) == {"a.png": [((1, 2, 4, 6), "Sedan")]}


@pytest.mark.parametrize("data", [labels("Hovercraft"), labels(file_name="other.png")])
def test_unmapped_class_or_missing_image_stops_scoring(data):
    with pytest.raises(bench.BenchError):
        bench.load_truth(data, ["a.png"])


def test_run_drops_people_and_maps_groups(tmp_path):
    import cv2

    class Fake:
        def detect(self, image):
            return [Detection(A, "person", 0.9), Detection(B, "motorcycle", 0.4),
                    Detection(C, "truck", 0.8)]

    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((20, 60, 3), np.uint8))
    [row] = bench.run(Fake(), [path])
    assert [d["group"] for d in row["detections"]] == ["heavy", "two_wheeler"]
