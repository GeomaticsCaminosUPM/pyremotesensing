"""Combined change score per pixel from several indices."""

from __future__ import annotations

import warnings

import numpy as np

from .difference import YearInterval

_MAD_TO_STD = 1.4826  # median absolute deviation of a normal variable to its standard deviation


def robust_standardize(values: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 MAD), NaN kept.

    Args:
        values: Image.

    Returns:
        Standardized image.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full_like(values, np.nan, dtype="float64")
    median = np.median(finite)
    scale = np.median(np.abs(finite - median)) * _MAD_TO_STD
    return (values - median) / (scale if scale != 0 else 1e-6)


def change_score(
    interval: YearInterval,
    reference_percentile: int = 99,
    minimum_supporting: int = 2,
    single_strong_z: float = 6.0,
    allow_single_strong: bool = True,
) -> dict[str, np.ndarray]:
    """Score one interval.

    An index supports change at a pixel when its standardized difference is above the given
    percentile of its own image.

    Args:
        interval: Differences of two years.
        reference_percentile: Percentile used as the threshold of each index.
        minimum_supporting: Indices needed to flag a pixel.
        single_strong_z: A single index above this value also flags it.
        allow_single_strong: Use the single index rule.

    Returns:
        ``combined_score`` (mean standardized difference), ``supporting_index_count``,
        ``primary_index`` (position of the largest one in ``interval.absolute_differences``) and
        ``change_flag``. Pixels without data have a NaN score and no flag.
    """
    standardized = [robust_standardize(v) for v in interval.absolute_differences.values()]
    exceeds = []
    for z in standardized:
        finite = z[np.isfinite(z)]
        exceeds.append(z > (np.percentile(finite, reference_percentile) if finite.size else np.inf))
    stacked = np.stack(standardized)
    filled = np.where(np.isfinite(stacked), stacked, -np.inf)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay NaN
        combined = np.nanmean(stacked, axis=0)
        largest = np.nanmax(stacked, axis=0)
    count = np.sum(exceeds, axis=0).astype("int16")
    flag = count >= minimum_supporting
    if allow_single_strong:
        flag = flag | (largest > single_strong_z)
    return {
        "combined_score": combined,
        "supporting_index_count": count,
        "primary_index": np.argmax(filled, axis=0),
        "change_flag": flag,
    }
