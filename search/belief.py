"""Minimal negative-evidence update for the search-lane contract."""
from bisect import bisect_right


def passage_detection(table, regime, height_px, in_view):
    if regime == "none":
        return 0.0
    boundaries = table["height_bins_px"]
    index = max(0, min(len(boundaries) - 2, bisect_right(boundaries, height_px) - 1))
    return in_view * table["p_detect"][regime][index] * table["p_recognise"][regime][index]


def negative_update(weights, passages, detection, *, reviewed):
    """Apply one reviewed camera window. Passages map route IDs to clock coverage."""
    if not reviewed:
        return dict(weights)
    updated = {
        route: weight * (1 - detection * passages.get(route, 0.0))
        for route, weight in weights.items()
    }
    total = sum(updated.values())
    if total <= 0:
        raise ValueError("Evidence eliminated all routes")
    return {route: weight / total for route, weight in updated.items()}
