"""Gram-Schmidt spectral sharpening and its quality measures.

The spatial detail comes from a high resolution band, the spectra from the multispectral image
(Laben and Brower, 2000).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rasterio.enums import Resampling

from .raster import Grid
from .resample import reproject_stack


@dataclass(frozen=True)
class SharpeningResult:
    """Output of :func:`gram_schmidt_sharpening`.

    Attributes:
        fused: Float32 (bands, rows, cols), NaN outside the mask.
        valid_mask: Pixels used.
        synthetic_pan: Low resolution panchromatic band of the multispectral image.
    """

    fused: np.ndarray
    valid_mask: np.ndarray
    synthetic_pan: np.ndarray


def synthetic_pan(multispectral: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted mean of the multispectral bands.

    Args:
        multispectral: (bands, rows, cols).
        weights: One weight per band, equal by default.

    Returns:
        (rows, cols).
    """
    n = multispectral.shape[0]
    w = np.ones(n) / n if weights is None else np.asarray(weights)
    return np.tensordot(w / w.sum(), multispectral, axes=(0, 0))


def match_histogram(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Give ``values`` the cumulative distribution of ``reference``.

    Args:
        values: 1-D values to change.
        reference: 1-D target values.

    Returns:
        Float64 array of the shape of ``values``.
    """
    _, inverse, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    target, target_counts = np.unique(reference.ravel(), return_counts=True)
    quantiles = np.cumsum(counts) / values.size
    target_quantiles = np.cumsum(target_counts) / reference.size
    return np.interp(quantiles, target_quantiles, target)[inverse].reshape(values.shape)


def _forward(components: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Classical Gram-Schmidt of a stack of images taken as vectors."""
    n = components.shape[0]
    flat = components.reshape(n, -1).astype(np.float64)
    ortho = np.zeros_like(flat)
    coefficients = np.eye(n)
    for i in range(n):
        vector = flat[i].copy()
        for j in range(i):
            denominator = np.dot(ortho[j], ortho[j])
            projection = np.dot(vector, ortho[j]) / denominator if denominator > 0 else 0.0
            coefficients[i, j] = projection
            vector = vector - projection * ortho[j]
        ortho[i] = vector
    return ortho.reshape(components.shape), coefficients


def _inverse(ortho: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Inverse of :func:`_forward`."""
    n = ortho.shape[0]
    flat = ortho.reshape(n, -1).astype(np.float64)
    out = np.zeros_like(flat)
    for i in range(n):
        vector = flat[i].copy()
        for j in range(i):
            vector = vector + coefficients[i, j] * flat[j]
        out[i] = vector
    return out.reshape(ortho.shape)


def gram_schmidt_sharpening(
    multispectral: np.ndarray, high_resolution_band: np.ndarray, mask: np.ndarray
) -> SharpeningResult:
    """Sharpen a multispectral image with a high resolution band.

    Both inputs must be on the fine grid already, see
    :func:`~pyremotesensing.resample.reproject_stack`.

    Args:
        multispectral: (bands, rows, cols).
        high_resolution_band: (rows, cols).
        mask: True where both inputs are valid.

    Returns:
        The sharpened bands.

    Raises:
        ValueError: The shapes do not match.
    """
    if multispectral.ndim != 3:
        raise ValueError("multispectral must be (bands, rows, cols)")
    if high_resolution_band.shape != multispectral.shape[1:]:
        raise ValueError("high_resolution_band must have the shape of one multispectral band")
    fill = np.where(mask, multispectral, 0.0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    high = np.where(mask, high_resolution_band, 0.0)
    high = np.where(np.isfinite(high), high, 0.0)

    pan = synthetic_pan(fill)
    matched = high.copy()
    if mask.any():
        matched[mask] = match_histogram(high[mask], pan[mask])
    ortho, coefficients = _forward(np.concatenate([pan[np.newaxis], fill], axis=0))
    ortho[0] = matched
    fused = _inverse(ortho, coefficients)[1:]
    fused = np.where(mask[np.newaxis], fused, np.nan).astype(np.float32)
    return SharpeningResult(fused=fused, valid_mask=mask, synthetic_pan=pan)


def spectral_angle(original: np.ndarray, other: np.ndarray) -> float:
    """Mean angle between the spectra of two images, in radians.

    Args:
        original: (bands, rows, cols).
        other: Same shape.

    Returns:
        Mean angle over pixels valid in both, NaN if there is none.
    """
    mask = np.all(np.isfinite(original), axis=0) & np.all(np.isfinite(other), axis=0)
    if not mask.any():
        return float("nan")
    a, b = original[:, mask].T, other[:, mask].T
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cosine = np.sum(a * b, axis=1) / np.where(norm == 0, np.nan, norm)
    return float(np.nanmean(np.arccos(np.clip(cosine, -1.0, 1.0))))


def band_quality(
    original: np.ndarray, degraded: np.ndarray, band_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """Per band comparison of two images on one grid.

    Args:
        original: Reference (bands, rows, cols).
        degraded: Image to check.
        band_names: Names of the bands.

    Returns:
        Columns ``band``, ``correlation``, ``mean_diff``, ``stddev_diff``, ``rmse``.
    """
    rows = []
    names = band_names or [f"band_{i + 1}" for i in range(original.shape[0])]
    for name, a, b in zip(names, original, degraded):
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        rows.append({
            "band": name,
            "correlation": float(np.corrcoef(a, b)[0, 1]) if a.size > 1 else np.nan,
            "mean_diff": float(np.mean(b) - np.mean(a)) if a.size else np.nan,
            "stddev_diff": float(np.std(b) - np.std(a)) if a.size else np.nan,
            "rmse": float(np.sqrt(np.mean((a - b) ** 2))) if a.size else np.nan,
        })
    return pd.DataFrame(rows)


def sharpening_quality(
    original: np.ndarray,
    fused: np.ndarray,
    fine: Grid,
    coarse: Grid,
    band_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Average the sharpened image back to the coarse grid and compare with the original.

    Args:
        original: Multispectral image on ``coarse``.
        fused: Sharpened image on ``fine``.
        fine: Fine grid.
        coarse: Coarse grid.
        band_names: Names of the bands.

    Returns:
        :func:`band_quality` plus the column ``mean_spectral_angle_rad``.
    """
    degraded = reproject_stack(fused, fine, coarse, resampling=Resampling.average)
    report = band_quality(original, degraded, band_names)
    report["mean_spectral_angle_rad"] = spectral_angle(original, degraded)
    return report
