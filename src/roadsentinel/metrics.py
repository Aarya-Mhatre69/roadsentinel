"""Scoring functions (spec section 9). Pure Python so they are easy to audit."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a proportion. Assumes independent samples."""
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def cluster_bootstrap(groups: Sequence[Sequence[float]], statistic: Callable[[list[float]], float],
                      rounds: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval that resamples whole groups (videos), because their samples are related."""
    usable = [list(g) for g in groups if g]
    if len(usable) < 2:
        return None
    rng = random.Random(seed)
    results = sorted(
        statistic([v for g in rng.choices(usable, k=len(usable)) for v in g]) for _ in range(rounds)
    )
    return (results[int(0.025 * (rounds - 1))], results[int(0.975 * (rounds - 1))])


def plate_scores(rows: Sequence[tuple[str, str, bool]]) -> dict:
    """rows = (truth, prediction, confirmed). Abstentions are always reported."""
    total = len(rows)
    confirmed = [(t, p) for t, p, ok in rows if ok]
    exact_confirmed = sum(t == p for t, p in confirmed)
    exact_all = sum(t == p for t, p, _ in rows)
    characters = sum(len(t) for t, _, _ in rows)
    return {
        "plates": total,
        "confirmed": len(confirmed),
        "share_confirmed": len(confirmed) / total if total else None,
        "exact_among_confirmed": exact_confirmed / len(confirmed) if confirmed else None,
        "exact_among_confirmed_interval": wilson_interval(exact_confirmed, len(confirmed)),
        "exact_all": exact_all / total if total else None,
        "character_error_rate":
            sum(edit_distance(t, p) for t, p, _ in rows) / characters if characters else None,
    }


def violation_scores(rows: Sequence[tuple[bool, str]]) -> dict:
    """rows = (truly_violating, decision) with decision in violation | clear | unsure.

    An 'unsure' on a real violation counts against recall.
    """
    allowed = {"violation", "clear", "unsure"}
    if any(d not in allowed for _, d in rows):
        raise ValueError(f"decision must be one of {sorted(allowed)}")
    flagged = sum(d == "violation" for _, d in rows)
    hits = sum(t and d == "violation" for t, d in rows)
    positives = sum(t for t, _ in rows)
    precision = hits / flagged if flagged else None
    recall = hits / positives if positives else None
    f1 = None
    if precision is not None and recall is not None:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "cases": len(rows),
        "precision": precision,
        "precision_interval": wilson_interval(hits, flagged),
        "recall": recall,
        "recall_interval": wilson_interval(hits, positives),
        "f1": f1,
        "share_unsure": sum(d == "unsure" for _, d in rows) / len(rows) if rows else None,
    }


def speed_scores(rows: Sequence[tuple[float, tuple[float, float, float] | None]]) -> dict:
    """rows = (true_kmh, (estimate, low, high) or None when the engine abstained)."""
    answered = [(truth, est) for truth, est in rows if est is not None]
    errors = sorted(abs(truth - est[0]) for truth, est in answered)
    return {
        "passes": len(rows),
        "share_abstained": (len(rows) - len(answered)) / len(rows) if rows else None,
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        # Nearest-rank percentile
        "p95_absolute_error": errors[math.ceil(0.95 * len(errors)) - 1] if errors else None,
        "range_contains_truth":
            sum(e[1] <= t <= e[2] for t, e in answered) / len(answered) if answered else None,
    }
