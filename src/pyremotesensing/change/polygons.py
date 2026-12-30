"""Change score summarised per polygon."""

from __future__ import annotations

from collections.abc import Mapping

import geopandas as gpd
import numpy as np
import pandas as pd

from ..raster import Grid
from ..zonal import rasterize_ids, zonal_statistics


def change_per_polygon(
    polygons: gpd.GeoDataFrame, score: Mapping[str, np.ndarray], grid: Grid
) -> pd.DataFrame:
    """Summarise the result of :func:`~pyremotesensing.change.score.change_score` per polygon.

    Every pixel a polygon touches counts.

    Args:
        polygons: Polygons in any CRS.
        score: Output of ``change_score``.
        grid: Grid of the score images, in a metric CRS.

    Returns:
        Indexed like ``polygons``: ``valid_pixel_count``, ``valid_fraction``, ``changed_pixel_count``,
        ``changed_pixel_fraction``, ``maximum_change_score``, ``mean_change_score``,
        ``percentile_95_change_score``, ``supporting_index_count`` and ``mixed_pixel_flag`` (the
        polygon is smaller than one pixel).
    """
    projected = polygons.to_crs(grid.crs)
    ids = rasterize_ids(projected, grid, all_touched=True)
    positions = range(len(polygons))
    values = score["combined_score"]
    valid_ids = np.where(np.isfinite(values), ids, -1)
    inside = np.bincount(ids[ids >= 0], minlength=len(polygons))
    stats = zonal_statistics(valid_ids, values, positions, ("count", "max", "mean", "p95"))
    changed = zonal_statistics(valid_ids, score["change_flag"].astype(float), positions, ("sum",))
    support = zonal_statistics(valid_ids, score["supporting_index_count"].astype(float), positions, ("max",))
    valid = stats["count"].to_numpy().astype("int64")
    changed_count = np.nan_to_num(changed["sum"].to_numpy()).astype("int64")
    return pd.DataFrame(
        {
            "valid_pixel_count": valid,
            "valid_fraction": np.where(inside > 0, valid / np.maximum(inside, 1), 0.0),
            "changed_pixel_count": changed_count,
            "changed_pixel_fraction": np.where(valid > 0, changed_count / np.maximum(valid, 1), np.nan),
            "maximum_change_score": stats["max"].to_numpy(),
            "mean_change_score": stats["mean"].to_numpy(),
            "percentile_95_change_score": stats["p95"].to_numpy(),
            "supporting_index_count": np.nan_to_num(support["max"].to_numpy()).astype("int64"),
            "mixed_pixel_flag": (projected.geometry.area < abs(grid.transform.a) ** 2).to_numpy(),
        },
        index=polygons.index,
    )
