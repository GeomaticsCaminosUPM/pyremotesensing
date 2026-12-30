"""Median and percentile composites of image time series."""

from __future__ import annotations

import warnings

import numpy as np


def composite(
    stack: np.ndarray, percentile: float | None = None, minimum_observations: int = 1
) -> np.ndarray:
    """Reduce a time series to one image, ignoring NaN.

    Args:
        stack: (time, rows, cols), NaN where a pixel is not usable.
        percentile: Percentile from 0 to 100. ``None`` takes the median.
        minimum_observations: Pixels with fewer valid values are NaN.

    Returns:
        (rows, cols) with the dtype of a float input.
    """
    data = stack if np.issubdtype(stack.dtype, np.floating) else stack.astype(np.float32)
    count = np.isfinite(data).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels stay NaN
        if percentile is None:
            out = np.nanmedian(data, axis=0)
        else:
            out = np.nanpercentile(data, percentile, axis=0)
    return np.where(count >= minimum_observations, out, np.nan).astype(data.dtype)


def composites_by_period(
    stack: np.ndarray,
    periods: np.ndarray,
    percentile: float | None = None,
    minimum_observations: int = 1,
) -> dict[int, np.ndarray]:
    """One composite per period, for example per year.

    Periods without any pixel that reaches ``minimum_observations`` are left out.

    Args:
        stack: (time, rows, cols), NaN where not usable.
        periods: Period of each time step.
        percentile: As in :func:`composite`.
        minimum_observations: As in :func:`composite`.

    Returns:
        ``{period: (rows, cols)}``.

    Raises:
        ValueError: ``periods`` does not match the time axis.
    """
    periods = np.asarray(periods)
    if periods.shape[0] != stack.shape[0]:
        raise ValueError(f"{periods.shape[0]} periods for {stack.shape[0]} time steps")
    out: dict[int, np.ndarray] = {}
    for period in np.unique(periods):
        image = composite(stack[periods == period], percentile, minimum_observations)
        if np.isfinite(image).any():
            out[int(period)] = image
    return out
