"""Hungarian assignment (Kuhn, 1955) of clusters to named classes or to another run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .spectra import centroid_distances


def align_clusters(reference: np.ndarray, other: np.ndarray) -> dict[int, int]:
    """Match the clusters of two runs by the distance of their centroids.

    Args:
        reference: (clusters, bands) of the reference run.
        other: (clusters, bands) of the run to renumber, in the same units.

    Returns:
        ``{id in other: id in reference}``, for :func:`remap`.
    """
    rows, cols = linear_sum_assignment(centroid_distances(np.asarray(other), np.asarray(reference)))
    return {int(r): int(c) for r, c in zip(rows, cols)}


def contingency_table(
    clusters: Sequence[int], labels: Sequence[str], n_clusters: int, classes: Sequence[str]
) -> pd.DataFrame:
    """Count reference samples per class and cluster.

    Args:
        clusters: Cluster of each sample, negative or missing values are skipped.
        labels: Known class of each sample, unknown classes are skipped.
        n_clusters: Number of clusters.
        classes: Class names.

    Returns:
        Rows are classes, columns are cluster ids.
    """
    table = pd.DataFrame(0, index=list(classes), columns=list(range(n_clusters)))
    for cluster, label in zip(clusters, labels):
        if pd.notna(cluster) and cluster >= 0 and label in table.index:
            table.loc[label, int(cluster)] += 1
    return table


def assign_classes(contingency: pd.DataFrame) -> tuple[dict[int, str], bool]:
    """One-to-one assignment of clusters to classes with the most agreement.

    Args:
        contingency: Table of :func:`contingency_table`.

    Returns:
        ``{cluster: class}`` and a flag that is True when a class has two equally good clusters.
    """
    values = contingency.to_numpy()
    rows, cols = linear_sum_assignment(-values)
    mapping = {int(contingency.columns[c]): contingency.index[r] for r, c in zip(rows, cols)}
    top = -np.sort(-values, axis=1)
    ambiguous = values.shape[1] > 1 and bool(np.any((top[:, 0] > 0) & (top[:, 0] == top[:, 1])))
    return mapping, ambiguous


def agreement_percent(
    clusters: Sequence[int], labels: Sequence[str], mapping: Mapping[int, str], classes: Sequence[str]
) -> float:
    """Percent of reference samples whose cluster maps to their class.

    Args:
        clusters: Cluster of each sample.
        labels: Known class of each sample.
        mapping: ``{cluster: class}``.
        classes: Class names, samples of other classes are skipped.

    Returns:
        0 to 100, 0 without samples.
    """
    pairs = [
        (c, v) for c, v in zip(clusters, labels) if v in classes and pd.notna(c) and c >= 0
    ]
    correct = sum(mapping.get(int(c)) == v for c, v in pairs)
    return 100.0 * correct / len(pairs) if pairs else 0.0


def validate_mapping(mapping: Mapping[int, str], n_clusters: int, classes: Sequence[str]) -> None:
    """Check a mapping written by hand.

    Every cluster needs one class, no class is used twice and, with as many clusters as classes,
    every class is used.

    Args:
        mapping: ``{cluster: class}``.
        n_clusters: Number of clusters.
        classes: Allowed class names.

    Raises:
        ValueError: The mapping breaks a rule.
    """
    if set(mapping) != set(range(n_clusters)):
        raise ValueError(f"mapping must define clusters {list(range(n_clusters))}, got {sorted(mapping)}")
    unknown = [v for v in mapping.values() if v not in classes]
    if unknown:
        raise ValueError(f"unknown classes {unknown}, choose from {list(classes)}")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("mapping must not repeat a class")
    if n_clusters == len(classes) and set(mapping.values()) != set(classes):
        raise ValueError("mapping must cover every class")


def remap(labels: np.ndarray, mapping: Mapping[int, int | str], classes: Sequence[str] = ()) -> np.ndarray:
    """Renumber a cluster raster.

    Args:
        labels: Cluster ids.
        mapping: Cluster to new id, or to a class name of ``classes``.
        classes: Class names, the output value is the position in this list.

    Returns:
        Int32 raster, -1 where the cluster is not in the mapping.
    """
    out = np.full(labels.shape, -1, dtype=np.int32)
    for cluster, value in mapping.items():
        out[labels == cluster] = list(classes).index(value) if isinstance(value, str) else value
    return out
