"""Spectral indices from a set of bands held as arrays."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from .table import INDICES


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide, with NaN where the denominator is zero or the result is not finite.

    Args:
        numerator: Numerator.
        denominator: Denominator.

    Returns:
        The quotient.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.asarray(numerator) / np.asarray(denominator)
    return np.where(np.isfinite(result), result, np.nan)


def normalized_difference(a: np.ndarray, b: np.ndarray, positive_only: bool = False) -> np.ndarray:
    """(a - b) / (a + b).

    Args:
        a: First band.
        b: Second band.
        positive_only: NaN also where ``a + b`` is negative.

    Returns:
        The index.
    """
    out = safe_divide(a - b, a + b)
    return np.where((a + b) > 0, out, np.nan) if positive_only else out


def compute_index(
    name: str,
    bands: Mapping[str, np.ndarray],
    positive_only: bool = False,
    clip: bool = False,
    minimum_reflectance: float | None = None,
) -> np.ndarray:
    """One index of :data:`~pyremotesensing.indices.table.INDICES`.

    Args:
        name: Index name.
        bands: ``{band name: array}``. ``spectral_flatness`` uses every band given.
        positive_only: For differences, NaN where the sum of the two bands is not positive.
        clip: Clip the result to [-1, 1].
        minimum_reflectance: For ratios, NaN where a band is below this value.

    Returns:
        The index.

    Raises:
        KeyError: Unknown index or missing band.
    """
    if name not in INDICES:
        raise KeyError(f"unknown index {name!r}, choose from {sorted(INDICES)}")
    index = INDICES[name]
    needed = index.bands or tuple(bands)
    missing = [b for b in needed if b not in bands]
    if missing:
        raise KeyError(f"index {name!r} needs bands {missing}")
    arrays = [np.asarray(bands[b]) for b in needed]
    if index.kind == "difference":
        out = normalized_difference(*arrays, positive_only=positive_only)
    elif index.kind == "ratio":
        out = safe_divide(*arrays)
        if minimum_reflectance is not None:
            out = np.where((arrays[0] >= minimum_reflectance) & (arrays[1] >= minimum_reflectance), out, np.nan)
    else:
        with np.errstate(invalid="ignore"):
            out = index.function(*arrays, divide=safe_divide)
    return np.clip(out, -1.0, 1.0) if clip else out


def compute_indices(
    bands: Mapping[str, np.ndarray],
    names: Iterable[str],
    positive_only: bool = False,
    clip: bool = False,
    minimum_reflectance: float | None = None,
) -> dict[str, np.ndarray]:
    """Several indices. The arguments are those of :func:`compute_index`.

    Args:
        bands: ``{band name: array}``.
        names: Index names.
        positive_only: See :func:`compute_index`.
        clip: See :func:`compute_index`.
        minimum_reflectance: See :func:`compute_index`.

    Returns:
        ``{index name: array}``.
    """
    return {n: compute_index(n, bands, positive_only, clip, minimum_reflectance) for n in names}
