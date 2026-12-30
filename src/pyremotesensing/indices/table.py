"""Table of spectral indices: bands, formula and reference.

Band names are ``blue``, ``green``, ``red``, ``nir``, ``swir1`` and ``swir2``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpectralIndex:
    """One index.

    Attributes:
        bands: Common names of the bands, in the order the formula takes them.
        formula: Text of the formula.
        reference: Source of the index.
        kind: ``difference`` for (a - b) / (a + b), ``ratio`` for a / b, ``other``.
        function: Computation for ``other``.
    """

    bands: tuple[str, ...]
    formula: str
    reference: str
    kind: str = "difference"
    function: Callable[..., np.ndarray] | None = None


def _ibi(swir1: np.ndarray, nir: np.ndarray, red: np.ndarray, green: np.ndarray, divide: Callable) -> np.ndarray:
    """IBI of Xu (2008)."""
    a = divide(2 * swir1, swir1 + nir)
    b = divide(nir, nir + red) + divide(green, green + swir1)
    return divide(a - b, a + b)


def _flatness(*bands: np.ndarray, divide: Callable) -> np.ndarray:
    """Standard deviation over the bands divided by their mean."""
    stack = np.stack(bands)
    mean = np.nanmean(stack, axis=0)
    return np.where(mean > 0, divide(np.nanstd(stack, axis=0), mean), np.nan)


def _mean(*bands: np.ndarray, divide: Callable) -> np.ndarray:
    """Mean of the bands."""
    return sum(bands[1:], bands[0]) / len(bands)


INDICES: dict[str, SpectralIndex] = {
    "ndvi": SpectralIndex(("nir", "red"), "(nir - red) / (nir + red)", "Rouse et al. (1974)"),
    "mndwi": SpectralIndex(("green", "swir1"), "(green - swir1) / (green + swir1)", "Xu (2006)"),
    "ndbi": SpectralIndex(("swir1", "nir"), "(swir1 - nir) / (swir1 + nir)", "Zha, Gao and Ni (2003)"),
    "ui": SpectralIndex(("swir2", "nir"), "(swir2 - nir) / (swir2 + nir)", "Kawamura et al. (1996)"),
    "vrnir_bi": SpectralIndex(("red", "nir"), "(red - nir) / (red + nir)", "Estoque and Murayama (2015)"),
    "vgnir_bi": SpectralIndex(("green", "nir"), "(green - nir) / (green + nir)", "Estoque and Murayama (2015)"),
    "ibi": SpectralIndex(
        ("swir1", "nir", "red", "green"),
        "(a - b) / (a + b), a = 2 swir1 / (swir1 + nir), b = nir / (nir + red) + green / (green + swir1)",
        "Xu (2008)", "other", _ibi,
    ),
    "clay_ratio": SpectralIndex(("swir1", "swir2"), "swir1 / swir2", "Sabins (1999)", "ratio"),
    "brightness": SpectralIndex(("blue", "green", "red"), "mean of blue, green, red", "this package", "other", _mean),
    "swir_albedo": SpectralIndex(("swir1", "swir2"), "mean of swir1, swir2", "this package", "other", _mean),
    "spectral_flatness": SpectralIndex((), "std(bands) / mean(bands)", "this package", "other", _flatness),
}
