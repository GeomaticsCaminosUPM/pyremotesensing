"""Year of change from a series of change scores."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChangeYear:
    """Result of :func:`select_change_year`.

    Attributes:
        detected: A persistent change was found. ``None`` without data.
        year: End year of the interval of the change.
        status: ``resolved``, ``interval_only`` or ``no_change``.
        interval_start: First year of the interval.
        interval_end: Last year of the interval.
        uncertainty: Length of the interval in years, at least 1.
        confidence: Heuristic value from 0 to 1, not a probability.
    """

    detected: bool | None
    year: int | None
    status: str
    interval_start: int | None
    interval_end: int | None
    uncertainty: int | None
    confidence: float


def select_change_year(
    years: Sequence[int],
    scores: Sequence[float],
    changed_fractions: Sequence[float],
    minimum_changed_fraction: float = 0.10,
    minimum_persistent_years: int = 2,
    smoothing_window: int = 3,
) -> ChangeYear:
    """Largest change that persists in the following intervals.

    Args:
        years: End year of each interval, ascending.
        scores: Change score of each interval.
        changed_fractions: Changed share of the pixels in each interval.
        minimum_changed_fraction: Share needed to make an interval a candidate.
        minimum_persistent_years: Candidates needed from the break onwards.
        smoothing_window: Width of the moving average of the scores.

    Returns:
        The result. With one interval the year cannot be resolved.
    """
    if len(years) == 0:
        return ChangeYear(None, None, "no_change", None, None, None, 0.0)
    values = np.array(scores, dtype="float64")
    fractions = np.array(changed_fractions, dtype="float64")
    if len(years) == 1:
        detected = bool(fractions[0] >= minimum_changed_fraction)
        return ChangeYear(
            None if np.isnan(fractions[0]) else detected, None, "interval_only", years[0], years[0], None,
            float(np.clip(np.nan_to_num(values[0]) / (np.nan_to_num(values[0]) + 3.0), 0.0, 1.0))
            if detected else 0.0,
        )
    smoothed = _moving_average(values, smoothing_window)
    found = _persistent_break(smoothed, fractions >= minimum_changed_fraction, minimum_persistent_years)
    if found is None:
        return ChangeYear(False, None, "no_change", None, None, None, 0.0)
    start = years[found - 1] if found > 0 else years[0]
    end = years[found]
    magnitude = float(np.nan_to_num(smoothed[found]))
    confidence = float(np.clip(magnitude / (magnitude + 3.0), 0.0, 1.0)) if magnitude > 0 else 0.0
    return ChangeYear(True, end, "resolved", start, end, max(1, end - start), confidence)


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that ignores NaN."""
    if window < 2 or len(values) < 2:
        return values
    half = window // 2
    out = np.copy(values)
    for i in range(len(values)):
        part = values[max(0, i - half) : i + half + 1]
        finite = part[np.isfinite(part)]
        out[i] = np.mean(finite) if finite.size else np.nan
    return out


def _persistent_break(scores: np.ndarray, candidates: np.ndarray, persistent: int) -> int | None:
    """Candidate with the highest score that is followed by enough candidates."""
    n = len(scores)
    best, best_score = None, -np.inf
    for i in range(n):
        if not candidates[i] or candidates[i : i + 1 + persistent].sum() < min(persistent, n - i):
            continue
        score = np.nan_to_num(scores[i], nan=-np.inf)
        if score > best_score:
            best, best_score = i, score
    return best


def last_change_year(flags_by_year: Mapping[int, np.ndarray]) -> np.ndarray:
    """Latest flagged year of every pixel.

    Args:
        flags_by_year: ``{year: boolean image}``.

    Returns:
        Uint16 image, 0 where never flagged.

    Raises:
        ValueError: No year is given.
    """
    if not flags_by_year:
        raise ValueError("flags_by_year is empty")
    out = None
    for year in sorted(flags_by_year):
        flag = np.asarray(flags_by_year[year], bool)
        out = np.zeros(flag.shape, "uint16") if out is None else out
        out[flag] = year
    return out
