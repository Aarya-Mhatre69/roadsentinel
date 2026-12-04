"""Multi-frame plate voting (spec section 6.1).

Input is what a plate reader produces for each frame: for every character position, a
probability for each candidate character. Output is a ranked reading that is either
'confirmed' or 'unsure'.

Safety rules:
* Frames are combined by a quality-weighted AVERAGE of log-probabilities, so repeating the
  same frame does not make the result more confident.
* Known plate formats may re-rank candidates, but a reading changed by a format rule is
  never confirmed. The raw evidence-only reading is always returned.
* Thresholds are placeholders until they are set on validation data.
"""

from __future__ import annotations

import heapq
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

# Working patterns. They still need checking against the official registration rules.
FORMATS = {
    "state_series": re.compile(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}"),
    "bh_series": re.compile(r"\d{2}BH\d{4}[A-Z]{1,2}"),
}
FLOOR = 1e-4

# State and union territory codes used at the start of a state-series plate, including older codes
# still on the road. From general knowledge: check against the official list.
# XX is not a real code. This project reserves it for the made-up plates in its samples and tests.
STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY "
    "RJ SK TG TN TR TS UA UK UP WB XX".split())
# A letter the reader barely considered is not evidence for a different state code.
MIN_CODE_PROBABILITY = 0.02


@dataclass(frozen=True)
class FrameRead:
    frame: int
    chars: tuple[dict[str, float], ...]
    quality: float = 1.0  # 0..1: size, sharpness, exposure and angle combined

    @property
    def text(self) -> str:
        return "".join(max(position, key=position.get) for position in self.chars)

    @property
    def confidence(self) -> float:
        """Geometric mean of the top probability at each position."""
        if not self.chars:
            return 0.0
        return math.exp(sum(math.log(max(max(p.values()), FLOOR)) for p in self.chars) / len(self.chars))


@dataclass(frozen=True)
class VoteConfig:
    window: int = 3            # keep only the best read in each run of this many frames
    min_frames: int = 3
    min_confidence: float = 0.60
    min_margin: float = 0.30   # gap between the best and second-best candidate
    min_position: float = 0.70  # weakest single character allowed in a confirmed plate
    format_ratio: float = 0.5  # a format-fitting candidate may lead if at least this close
    top_k: int = 5


@dataclass(frozen=True)
class VoteResult:
    status: str                       # confirmed | unsure
    plate: str                        # ranked first, after format preference
    raw_vote: str                     # evidence only
    confidence: float                 # uncalibrated
    format: str | None
    candidates: tuple[tuple[str, float], ...]
    position_confidence: tuple[float, ...]
    used_frames: tuple[int, ...]
    skipped_frames: tuple[int, ...]
    reasons: tuple[str, ...]


def match_format(text: str) -> str | None:
    name = next((name for name, pattern in FORMATS.items() if pattern.fullmatch(text)), None)
    if name == "state_series" and text[:2] not in STATE_CODES:
        return None
    return name


LETTER_CLASS, DIGIT_CLASS = "L", "D"
MAX_CHANGES = 3


def _templates(length: int) -> list[tuple[str, str]]:
    """Plate layouts of exactly this length: (name, one class letter per position).

    State series: two letters, one or two digits, up to three letters, four digits.
    BH series: two digits, BH, four digits, one or two letters.
    """
    found = []
    for district in (1, 2):
        series = length - 6 - district
        if 0 <= series <= 3:
            found.append(("state_series", "LL" + "D" * district + "L" * series + "DDDD"))
    for tail in (1, 2):
        if length == 8 + tail:
            found.append(("bh_series", "DDLLDDDD" + "L" * tail))
    return found


def _format_repair(raw: str, raw_score: float,
                   positions: list[dict[str, float]]) -> tuple[str, float] | None:
    """The best reading that fits a plate layout, if the reader's own probabilities support it.

    It fixes look-alike mix-ups where the layout settles the class: a letter where a digit must
    be (O for 0, B for 8) or the reverse, and a state code that does not exist. Every character it
    changes must already have had some probability, and a few changes at most are made.
    """
    if len(raw) != len(positions):
        return None
    best = None
    for name, layout in _templates(len(raw)):
        chosen, score, changes = [], raw_score, 0
        for i, kind in enumerate(layout):
            options = {c: p for c, p in positions[i].items()
                       if c.isalpha() == (kind == LETTER_CLASS) and (kind == LETTER_CLASS or c.isdigit())}
            if name == "bh_series" and i in (2, 3):
                options = {c: p for c, p in options.items() if c == "BH"[i - 2]}
            if not options:
                break
            char = max(options, key=options.get)
            if char != raw[i]:
                if options[char] < MIN_CODE_PROBABILITY:
                    break
                changes += 1
                score *= options[char] / max(positions[i].get(raw[i], 0.0), FLOOR)
            chosen.append(char)
        else:
            text = "".join(chosen)
            # The two state letters must form a real code: take the best real pair.
            if name == "state_series" and text[:2] not in STATE_CODES:
                pairs = [(positions[0].get(c[0], 0.0) * positions[1].get(c[1], 0.0), c)
                         for c in STATE_CODES - {"XX"}]
                joint, code = max(pairs)
                if min(positions[0].get(code[0], 0.0), positions[1].get(code[1], 0.0)) < MIN_CODE_PROBABILITY:
                    continue
                base = max(positions[0].get(text[0], 0.0) * positions[1].get(text[1], 0.0), FLOOR * FLOOR)
                score *= joint / base
                changes += sum(a != b for a, b in zip(code, raw[:2])) - sum(a != b for a, b in zip(text[:2], raw[:2]))
                text = code + text[2:]
            if text != raw and 0 < changes <= MAX_CHANGES and match_format(text):
                if best is None or score > best[1]:
                    best = (text, score)
    return best


def _empty(reason: str) -> VoteResult:
    return VoteResult("unsure", "", "", 0.0, None, (), (), (), (), (reason,))


def thin(reads: Sequence[FrameRead], window: int) -> list[FrameRead]:
    """Neighbouring frames repeat the same errors, so keep the best read per time window."""
    best: dict[int, FrameRead] = {}
    for read in reads:
        key = read.frame // max(window, 1)
        if key not in best or read.quality * read.confidence > best[key].quality * best[key].confidence:
            best[key] = read
    return [best[key] for key in sorted(best)]


def _pool(reads: Sequence[FrameRead], position: int) -> dict[str, float]:
    alphabet = sorted({c for r in reads for c in r.chars[position]})
    total = sum(r.quality for r in reads)
    scores = {
        c: sum(r.quality * math.log(max(r.chars[position].get(c, 0.0), FLOOR)) for r in reads) / total
        for c in alphabet
    }
    peak = max(scores.values())
    weights = {c: math.exp(s - peak) for c, s in scores.items()}
    norm = sum(weights.values())
    return {c: w / norm for c, w in weights.items()}


def _top_sequences(positions: list[dict[str, float]], k: int) -> list[tuple[str, float]]:
    beam = [("", 1.0)]
    for distribution in positions:
        beam = heapq.nlargest(
            k, ((text + c, score * p) for text, score in beam for c, p in distribution.items()),
            key=lambda item: item[1],
        )
    return beam


def vote(reads: Sequence[FrameRead], config: VoteConfig = VoteConfig()) -> VoteResult:
    usable = [r for r in reads if r.chars and r.quality > 0 and all(r.chars)]
    if not usable:
        return _empty("no usable plate reads")
    kept = thin(usable, config.window)

    # Choose the length first. Reads of other lengths cannot vote position by position.
    by_length: dict[int, float] = defaultdict(float)
    for read in kept:
        by_length[len(read.chars)] += read.quality * read.confidence
    length = max(by_length, key=by_length.get)
    aligned = [r for r in kept if len(r.chars) == length]
    used = tuple(r.frame for r in aligned)
    skipped = tuple(sorted({r.frame for r in reads} - set(used)))

    positions = [_pool(aligned, i) for i in range(length)]
    candidates = _top_sequences(positions, config.top_k)
    raw, raw_score = candidates[0]
    plate, score = raw, raw_score
    reasons: list[str] = []
    if match_format(raw) is None:
        for text, value in candidates[1:]:
            if match_format(text) and value >= config.format_ratio * raw_score:
                plate, score = text, value
                reasons.append("format rule changed the leading reading")
                break
        else:
            repaired = _format_repair(raw, raw_score, positions)
            if repaired:
                plate, score = repaired
                reasons.append("plate layout rule changed the reading")
            else:
                reasons.append("reading fits no known plate format")

    margin = score - max((v for t, v in candidates if t != plate), default=0.0)
    position_confidence = tuple(positions[i][c] for i, c in enumerate(plate))

    if len(aligned) < config.min_frames:
        reasons.append(f"only {len(aligned)} independent frame(s); {config.min_frames} needed")
    if sum(by_length.values()) and by_length[length] / sum(by_length.values()) < 0.6:
        reasons.append("frames disagree on the number of characters")
    if score < config.min_confidence:
        reasons.append("overall confidence is below the threshold")
    if margin < config.min_margin:
        reasons.append("the top two readings are too close")
    if min(position_confidence) < config.min_position:
        weak = min(range(length), key=position_confidence.__getitem__)
        reasons.append(f"character {weak + 1} is uncertain")

    ranked = [(plate, score)] + [c for c in candidates if c[0] != plate]
    return VoteResult(
        status="unsure" if reasons else "confirmed",
        plate=plate, raw_vote=raw, confidence=score, format=match_format(plate),
        candidates=tuple(ranked), position_confidence=position_confidence,
        used_frames=used, skipped_frames=skipped, reasons=tuple(reasons),
    )


# Baselines the voter has to beat (spec section 6.1).
def sharpest_frame(reads: Sequence[FrameRead]) -> str:
    return max(reads, key=lambda r: r.quality).text if reads else ""


def most_confident_frame(reads: Sequence[FrameRead]) -> str:
    return max(reads, key=lambda r: r.confidence).text if reads else ""


def majority_vote(reads: Sequence[FrameRead]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for read in reads:
        counts[read.text] += 1
    return max(counts, key=counts.get) if counts else ""
