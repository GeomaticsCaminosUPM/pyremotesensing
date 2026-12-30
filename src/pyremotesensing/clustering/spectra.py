"""Spectra of the clusters and distances of pixels to their centroids."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def cluster_spectra(
    image: np.ndarray, labels: np.ndarray, band_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """Pixel count and median of every band per cluster.

    Args:
        image: (bands, rows, cols).
        labels: Cluster ids, negative where unclassified.
        band_names: Names of the bands.

    Returns:
        Indexed by ``cluster``: ``pixel_count`` and one column per band.
    """
    names = list(band_names) if band_names is not None else [f"band_{i + 1}" for i in range(image.shape[0])]
    keep = labels.ravel() >= 0
    frame = pd.DataFrame(image.reshape(image.shape[0], -1).T[keep], columns=names)
    grouped = frame.groupby(labels.ravel()[keep])
    out = grouped.median()
    out.insert(0, "pixel_count", grouped.size())
    out.index.name = "cluster"
    return out


def centroid_distances(pixels: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Euclidean distance of every pixel to every centroid.

    Args:
        pixels: (pixels, bands).
        centroids: (clusters, bands).

    Returns:
        (pixels, clusters).
    """
    difference = pixels[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    return np.sqrt(np.sum(difference**2, axis=2))
