"""Unsupervised classification of pixels.

Modules:
    kmeans: K-means and mini-batch K-means, choice of the number of clusters.
    spectra: spectrum and size of each cluster, distances to the centroids.
    assign: Hungarian assignment of clusters to classes or to another run.
"""

from .assign import (
    align_clusters,
    contingency_table,
    agreement_percent,
    assign_classes,
    remap,
    validate_mapping,
)
from .kmeans import (
    NODATA,
    Clustering,
    KMeansSettings,
    cluster_diagnostics,
    fit_kmeans,
    pixel_matrix,
    predict,
    select_cluster_count,
)
from .spectra import centroid_distances, cluster_spectra

__all__ = [
    "NODATA",
    "Clustering",
    "KMeansSettings",
    "agreement_percent",
    "align_clusters",
    "assign_classes",
    "centroid_distances",
    "cluster_diagnostics",
    "cluster_spectra",
    "contingency_table",
    "fit_kmeans",
    "pixel_matrix",
    "predict",
    "remap",
    "select_cluster_count",
    "validate_mapping",
]
