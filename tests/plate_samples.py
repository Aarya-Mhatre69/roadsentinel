"""Hand-written per-frame plate reads for tests. Every plate is made up."""

from roadsentinel.plates import FrameRead


def reads(rows: list[tuple[int, str, float, dict[int, tuple[str, float, str, float]]]],
          base: float = 0.97) -> list[FrameRead]:
    """rows = (frame, text, quality, {position: (top, p_top, other, p_other)})."""
    result = []
    for frame, text, quality, doubts in rows:
        chars = []
        for index, char in enumerate(text):
            if index in doubts:
                top, p_top, other, p_other = doubts[index]
                chars.append({top: p_top, other: p_other})
            else:
                chars.append({char: base})
        result.append(FrameRead(frame, tuple(chars), quality))
    return result


# Plate XX01DE4821: single frames confuse 8 with B and 1 with 7; together they resolve it.
CLEAR_READS = reads([
    (12, "XX01DE4B21", 0.38, {7: ("B", 0.55, "8", 0.42)}),
    (18, "XX01DE4821", 0.52, {7: ("8", 0.68, "B", 0.30)}),
    (24, "XX01DE4827", 0.47, {9: ("7", 0.51, "1", 0.46)}),
    (30, "XX01DE4821", 0.81, {7: ("8", 0.93, "B", 0.05)}),
    (36, "XX01DE4821", 0.90, {7: ("8", 0.96, "B", 0.03)}),
    (42, "XX01DE4821", 0.76, {9: ("1", 0.92, "7", 0.06)}),
])

# The last digit stays ambiguous between 4 and 1, so the voter must abstain.
DOUBTFUL_READS = reads([
    (9, "XX02DE1934", 0.44, {9: ("4", 0.52, "1", 0.45)}),
    (15, "XX02DE1931", 0.49, {9: ("1", 0.56, "4", 0.41)}),
    (21, "XX02DE1934", 0.55, {9: ("4", 0.54, "1", 0.43)}),
    (27, "XX02DE1931", 0.46, {9: ("1", 0.50, "4", 0.47)}),
])

SPEED_READS = reads([
    (4, "XX03DE7056", 0.70, {7: ("0", 0.90, "D", 0.07)}),
    (10, "XX03DE7056", 0.83, {}),
    (16, "XX03DE7056", 0.88, {}),
    (22, "XX03DE7056", 0.64, {9: ("6", 0.84, "8", 0.12)}),
])
