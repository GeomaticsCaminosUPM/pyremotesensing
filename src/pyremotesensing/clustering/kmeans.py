"""K-means on the pixels of a mask."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

#: Cluster id of pixels that are not classified.
NODATA = -1


@dataclass(frozen=True)
class KMeansSettings:
    """Settings of :func:`fit_kmeans`.

    Attributes:
        n_clusters: Number of clusters. ``None`` picks the best silhouette of ``candidates``.
        candidates: Numbers of clusters tested.
        max_iterations: Iterations of the final fit.
        n_init: Restarts of the final fit.
        seed: Random seed.
        standardize: Scale each band to mean 0 and variance 1.
        max_training_pixels: Larger sets are sampled for the final fit.
        minibatch: Use mini-batch K-means when the set is larger than that.
    """

    n_clusters: int | None = None
    candidates: tuple[int, ...] = (3, 4, 5)
    max_iterations: int = 15
    n_init: int = 20
    seed: int = 31415
    standardize: bool = True
    max_training_pixels: int = 1_000_000
    minibatch: bool = True


@dataclass(frozen=True)
class Clustering:
    """A fitted model and its results.

    Attributes:
        model: Fitted estimator.
        scaler: Fitted scaler, or ``None``.
        labels: (rows, cols) cluster ids, :data:`NODATA` outside the mask.
        centroids: One row per cluster in the units of the bands, index ``cluster``.
        diagnostics: Table of :func:`cluster_diagnostics`, empty if not run.
    """

    model: KMeans | MiniBatchKMeans
    scaler: StandardScaler | None
    labels: np.ndarray
    centroids: pd.DataFrame
    diagnostics: pd.DataFrame

    @property
    def n_clusters(self) -> int:
        """Number of clusters."""
        return len(self.centroids)


def pixel_matrix(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Finite pixels of a mask as a (pixels, bands) matrix.

    Args:
        image: (bands, rows, cols).
        mask: Boolean (rows, cols).

    Returns:
        The matrix.
    """
    pixels = image.reshape(image.shape[0], -1).T[mask.ravel()]
    return pixels[np.all(np.isfinite(pixels), axis=1)]


def cluster_diagnostics(
    pixels: np.ndarray, counts: Sequence[int], seed: int = 31415, silhouette_samples: int = 5000
) -> pd.DataFrame:
    """Fit a model for several numbers of clusters and measure each.

    Args:
        pixels: (pixels, bands), scaled if wanted.
        counts: Numbers of clusters.
        seed: Random seed.
        silhouette_samples: Pixels used by the silhouette score.

    Returns:
        Columns ``n_clusters``, ``inertia``, ``silhouette_score``, ``cluster_sizes``,
        ``percent_largest_cluster``.
    """
    rows = []
    rng = np.random.default_rng(seed)
    for k in counts:
        model = KMeans(n_clusters=k, n_init=10, random_state=seed, max_iter=15)
        labels = model.fit_predict(pixels)
        if pixels.shape[0] > silhouette_samples:
            index = rng.choice(pixels.shape[0], size=silhouette_samples, replace=False)
            score = silhouette_score(pixels[index], labels[index])
        else:
            score = silhouette_score(pixels, labels)
        sizes = np.bincount(labels, minlength=k)
        rows.append({
            "n_clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": score,
            "cluster_sizes": ",".join(str(s) for s in sizes),
            "percent_largest_cluster": 100.0 * float(sizes.max()) / sizes.sum(),
        })
    return pd.DataFrame(rows)


def select_cluster_count(diagnostics: pd.DataFrame) -> int:
    """Number of clusters with the highest silhouette score.

    Args:
        diagnostics: Table of :func:`cluster_diagnostics`.

    Returns:
        The number.

    Raises:
        ValueError: The table is empty.
    """
    if diagnostics.empty:
        raise ValueError("cannot choose a number of clusters from empty diagnostics")
    return int(diagnostics.loc[diagnostics["silhouette_score"].idxmax()]["n_clusters"])


def predict(
    image: np.ndarray,
    mask: np.ndarray,
    model: KMeans | MiniBatchKMeans,
    scaler: StandardScaler | None = None,
) -> np.ndarray:
    """Cluster id of every finite pixel of a mask, which may differ from the training mask.

    Args:
        image: (bands, rows, cols).
        mask: Boolean (rows, cols).
        model: Fitted model.
        scaler: Scaler fitted with the model.

    Returns:
        Int32 (rows, cols), :data:`NODATA` elsewhere.
    """
    usable = mask & np.all(np.isfinite(image), axis=0)
    labels = np.full(mask.shape, NODATA, dtype=np.int32)
    if usable.any():
        pixels = pixel_matrix(image, usable)
        labels[usable] = model.predict(scaler.transform(pixels) if scaler is not None else pixels)
    return labels


def fit_kmeans(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    band_names: Sequence[str] | None = None,
    settings: KMeansSettings = KMeansSettings(),
    diagnostics: bool = True,
) -> Clustering:
    """Cluster the pixels of a mask.

    Args:
        image: (bands, rows, cols).
        mask: Pixels to use, all by default.
        band_names: Columns of the centroid table.
        settings: Settings.
        diagnostics: Also test ``settings.candidates``. Always done when ``n_clusters`` is ``None``.

    Returns:
        The clustering.

    Raises:
        ValueError: There are fewer pixels than clusters.
    """
    mask = np.ones(image.shape[1:], dtype=bool) if mask is None else mask
    pixels = pixel_matrix(image, mask)
    required = settings.n_clusters or min(settings.candidates)
    if pixels.shape[0] < required:
        raise ValueError(f"only {pixels.shape[0]} valid pixels, need at least {required}")
    scaler = StandardScaler() if settings.standardize else None
    scaled = scaler.fit_transform(pixels) if scaler is not None else pixels
    table = (
        cluster_diagnostics(scaled, settings.candidates, settings.seed)
        if diagnostics or settings.n_clusters is None
        else pd.DataFrame()
    )
    k = settings.n_clusters or select_cluster_count(table)

    training = scaled
    large = scaled.shape[0] > settings.max_training_pixels
    if large:
        rng = np.random.default_rng(settings.seed)
        training = scaled[rng.choice(scaled.shape[0], size=settings.max_training_pixels, replace=False)]
    options = {
        "n_clusters": k, "max_iter": settings.max_iterations,
        "n_init": settings.n_init, "random_state": settings.seed,
    }
    if settings.minibatch and large:
        model = MiniBatchKMeans(batch_size=min(4096, training.shape[0]), **options)
    else:
        model = KMeans(**options)
    model.fit(training)

    centers = model.cluster_centers_
    centers = scaler.inverse_transform(centers) if scaler is not None else centers
    names = list(band_names) if band_names is not None else [f"band_{i + 1}" for i in range(image.shape[0])]
    centroids = pd.DataFrame(centers, columns=names)
    centroids.index.name = "cluster"
    return Clustering(model, scaler, predict(image, mask, model, scaler), centroids, table)
