"""Differences of index images between consecutive available years."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass
class YearInterval:
    """Change between two consecutive available years.

    Attributes:
        year_start: Earlier year.
        year_end: Later year.
        differences: ``{name: later - earlier}``.
        absolute_differences: ``{name: |later - earlier|}``.
        percentiles: ``{name: {percentile: value}}`` of the absolute differences.
    """

    year_start: int
    year_end: int
    differences: dict[str, np.ndarray]
    absolute_differences: dict[str, np.ndarray]
    percentiles: dict[str, dict[int, float]] = field(default_factory=dict)

    @property
    def interval_years(self) -> int:
        """Years between the two images."""
        return self.year_end - self.year_start


def annual_differences(
    by_year: Mapping[int, Mapping[str, np.ndarray]], percentiles: Sequence[int] = (95, 99)
) -> list[YearInterval]:
    """Differences of each pair of consecutive years. Missing years are not filled.

    Args:
        by_year: ``{year: {name: image}}``.
        percentiles: Percentiles reported for each absolute difference.

    Returns:
        Intervals in time order.
    """
    years = sorted(by_year)
    intervals = []
    for start, end in zip(years[:-1], years[1:]):
        before, after = by_year[start], by_year[end]
        differences = {n: np.asarray(after[n]) - np.asarray(before[n]) for n in before if n in after}
        absolute = {n: np.abs(d) for n, d in differences.items()}
        stats = {}
        for name, values in absolute.items():
            finite = values[np.isfinite(values)]
            stats[name] = {
                p: float(np.percentile(finite, p)) if finite.size else float("nan") for p in percentiles
            }
        intervals.append(YearInterval(start, end, differences, absolute, stats))
    return intervals
