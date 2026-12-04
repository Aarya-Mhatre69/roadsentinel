import csv

import pytest

from plate_samples import CLEAR_READS, DOUBTFUL_READS, reads
from roadsentinel import manifest, metrics
from roadsentinel.plates import FrameRead, VoteConfig, match_format, sharpest_frame, vote


# ---- plate voting ----

def test_vote_recovers_plate_from_noisy_frames():
    result = vote(CLEAR_READS)
    assert (result.plate, result.status) == ("XX01DE4821", "confirmed")


def test_vote_abstains_on_ambiguous_character():
    result = vote(DOUBTFUL_READS)
    assert result.status == "unsure"
    assert "character 10 is uncertain" in result.reasons


def test_repeating_a_frame_does_not_raise_confidence():
    one = reads([(0, "XX01DE4821", 0.5, {7: ("8", 0.6, "B", 0.4)})])
    many = [FrameRead(i * 10, one[0].chars, one[0].quality) for i in range(40)]
    assert vote(many).confidence == pytest.approx(vote(one).confidence)
    assert vote(many).status == "unsure"


def test_neighbouring_frames_are_thinned():
    track = [FrameRead(i, CLEAR_READS[4].chars, 0.9) for i in range(9)]
    assert len(vote(track, VoteConfig(window=3)).used_frames) == 3


def test_format_rule_never_confirms_a_changed_character():
    # Evidence prefers O at position 3; only the format prefers 0.
    track = reads([(f, "XXO1DE4821", 0.9, {2: ("O", 0.55, "0", 0.45)}) for f in (0, 10, 20, 30)])
    result = vote(track)
    assert result.raw_vote == "XXO1DE4821"
    assert result.plate == "XX01DE4821"
    assert result.status == "unsure"


def test_strong_unknown_format_is_left_unchanged():
    result = vote(reads([(f, "ZZZZ9999", 0.9, {}) for f in (0, 10, 20)]))
    assert result.plate == result.raw_vote == "ZZZZ9999"
    assert result.status == "unsure"


def test_other_lengths_do_not_vote_by_position():
    track = CLEAR_READS + reads([(60, "X01DE4821", 0.9, {})])
    result = vote(track)
    assert result.plate == "XX01DE4821"
    assert 60 in result.skipped_frames


@pytest.mark.parametrize("empty", [[], [FrameRead(0, (), 1.0)], [FrameRead(0, ({"A": 1.0},), 0.0)]])
def test_no_usable_reads(empty):
    assert vote(empty).status == "unsure"


def test_formats():
    assert match_format("MH12AB1234") == "state_series"
    assert match_format("24BH1234AA") == "bh_series"
    assert match_format("HELLO") is None


def test_sharpest_frame_baseline():
    assert sharpest_frame(CLEAR_READS) == "XX01DE4821"


# ---- metrics ----

def test_edit_distance():
    assert metrics.edit_distance("MH12", "MH1Z") == 1
    assert metrics.edit_distance("", "abc") == 3


def test_plate_scores_report_abstentions():
    scores = metrics.plate_scores([("AB12", "AB12", True), ("CD34", "CD35", True),
                                   ("EF56", "EF56", False), ("GH78", "", False)])
    assert scores["share_confirmed"] == 0.5
    assert scores["exact_among_confirmed"] == 0.5
    assert scores["exact_all"] == 0.5
    assert scores["character_error_rate"] == pytest.approx(5 / 16)


def test_wilson_matches_spec_example():
    low, high = metrics.wilson_interval(190, 200)
    assert low == pytest.approx(0.910, abs=0.002)
    assert high == pytest.approx(0.973, abs=0.002)
    assert metrics.wilson_interval(0, 0) is None


def test_unsure_counts_against_recall():
    scores = metrics.violation_scores([(True, "violation"), (True, "unsure"),
                                       (False, "violation"), (False, "clear")])
    assert (scores["precision"], scores["recall"], scores["share_unsure"]) == (0.5, 0.5, 0.25)
    with pytest.raises(ValueError):
        metrics.violation_scores([(True, "maybe")])


def test_speed_scores():
    scores = metrics.speed_scores([(50, (52, 48, 56)), (60, (54, 50, 58)), (40, None)])
    assert scores["mean_absolute_error"] == 4
    assert scores["p95_absolute_error"] == 6
    assert scores["range_contains_truth"] == 0.5
    assert scores["share_abstained"] == pytest.approx(1 / 3)


def test_cluster_bootstrap_needs_two_groups():
    mean = lambda v: sum(v) / len(v)
    assert metrics.cluster_bootstrap([[1, 1]], mean) is None
    assert metrics.cluster_bootstrap([[1, 1], [0, 0]], mean) == (0.0, 1.0)


# ---- manifest ----

def item(**changes):
    values = dict(item_id="i1", sha256="a" * 64, source_url="https://example.org/a", source_name="x",
                  creator="c", licence="CC BY 4.0", licence_url="https://example.org/l",
                  collected_on="2026-11-26", tier="A", session_or_video_id="v1", camera_id="",
                  condition="day", contains_faces="no", contains_plates="yes", split="train")
    return manifest.Item(**{**values, **changes})


def test_valid_manifest_passes():
    assert manifest.validate([item()]) == []


@pytest.mark.parametrize("changes", [
    {"tier": "C"}, {"tier": "B"}, {"licence": ""}, {"sha256": "abc"},
    {"collected_on": "26/11/2026"}, {"split": "training"}, {"condition": "sunny"},
])
def test_bad_items_are_rejected(changes):
    assert manifest.validate([item(**changes)])


def test_tier_b_allowed_only_for_experiments_and_never_trains_release():
    experiment = item(tier="B", split="experiment")
    assert manifest.validate([experiment]) == []
    assert manifest.training_items([experiment]) == []


def test_leakage_across_splits_is_rejected():
    errors = manifest.validate([item(), item(item_id="i2", sha256="b" * 64, split="test")])
    assert any("session v1" in e for e in errors)
    errors = manifest.validate([item(), item(item_id="i2", session_or_video_id="v2", split="test")])
    assert any(e.startswith("file ") for e in errors)


def test_training_fails_closed():
    with pytest.raises(ValueError):
        manifest.training_items([item(), item(item_id="bad", tier="C", sha256="c" * 64,
                                               session_or_video_id="v9")])


def test_fingerprint_changes_with_test_set():
    first = item(split="test")
    assert manifest.fingerprint([first]) != manifest.fingerprint(
        [first, item(item_id="i2", sha256="b" * 64, split="test")])


def test_manifest_cli(tmp_path):
    path = tmp_path / "m.csv"
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest.FIELDS)
        writer.writeheader()
        writer.writerow(item().__dict__)
    assert manifest.main([str(path)]) == 0
    path.write_text("item_id\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        manifest.load(path)


def sure_read(frame, text, doubts=None):
    chars = [{ch: 0.99} for ch in text]
    for index, options in (doubts or {}).items():
        chars[index] = options
    return FrameRead(frame, tuple(chars), 1.0)


def test_a_plate_with_an_impossible_state_code_is_never_confirmed():
    result = vote([sure_read(f, "OL01DE4821") for f in (3, 9, 15, 21)])
    assert result.status == "unsure" and result.format is None


def test_state_code_rule_suggests_a_real_code_but_never_confirms_it():
    reads_ = [sure_read(f, "OL01DE4821", {0: {"O": 0.7, "D": 0.29}}) for f in (3, 9, 15, 21)]
    result = vote(reads_)
    assert result.plate == "DL01DE4821" and result.raw_vote == "OL01DE4821"
    assert result.status == "unsure"
    assert any("changed the reading" in r for r in result.reasons)


def test_state_code_rule_needs_support_from_the_reader():
    reads_ = [sure_read(f, "OL01DE4821", {0: {"O": 0.99, "D": 0.005}}) for f in (3, 9, 15, 21)]
    result = vote(reads_)
    assert result.plate == "OL01DE4821" and result.status == "unsure"


def many(text, doubts, frames=(3, 9, 15, 21)):
    return [sure_read(f, text, doubts) for f in frames]


def test_layout_rule_turns_a_letter_in_a_digit_place_into_the_likely_digit():
    result = vote(many("DL01AB12O4", {8: {"O": 0.7, "0": 0.28}}))
    assert result.raw_vote == "DL01AB12O4" and result.plate == "DL01AB1204"
    assert result.status == "unsure"


def test_layout_rule_turns_a_digit_in_a_letter_place_into_the_likely_letter():
    result = vote(many("DL01A81234", {5: {"8": 0.7, "B": 0.29}}))
    assert result.plate == "DL01AB1234" and result.status == "unsure"


def test_layout_rule_handles_bh_plates():
    result = vote(many("24BH1234A8", {9: {"8": 0.7, "B": 0.29}}))
    assert result.plate == "24BH1234AB" and result.status == "unsure"


def test_layout_rule_never_invents_characters_the_reader_ignored():
    result = vote(many("DL01AB12O4", {8: {"O": 0.995, "0": 0.005}}))
    assert result.plate == "DL01AB12O4"


def test_layout_rule_will_not_rewrite_a_whole_plate():
    # Four digit places hold letters; at most three changes are allowed.
    doubts = {6: {"O": 0.6, "0": 0.4}, 7: {"I": 0.6, "1": 0.4},
              8: {"B": 0.6, "8": 0.4}, 9: {"S": 0.6, "5": 0.4}}
    result = vote(many("DL01ABOIBS", doubts))
    assert result.plate == "DL01ABOIBS"


def test_a_plate_that_already_fits_is_left_alone_and_can_be_confirmed():
    result = vote(many("DL01AB1204", {}))
    assert (result.plate, result.status) == ("DL01AB1204", "confirmed")
