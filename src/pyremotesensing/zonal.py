"""Statistics and majority class per polygon.

Polygons are burned once into an id raster, then the pixels are grouped by id.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from rasterio.features import rasterize

from .raster import Grid

_STATISTICS = ("count", "sum", "mean", "median", "min", "max", "std", "p95")


def rasterize_ids(
    polygons: gpd.GeoDataFrame,
    grid: Grid,
    id_column: str | None = None,
    interior_buffer_m: float = 0.0,
    all_touched: bool = False,
) -> np.ndarray:
    """Raster with the id of the polygon of each pixel, -1 outside.

    Args:
        polygons: Polygons in the CRS of the grid.
        grid: Target grid.
        id_column: Integer id column. Without it the row position is used.
        interior_buffer_m: Distance the polygons are shrunk by before burning.
        all_touched: Burn every touched pixel, not only pixel centres inside.

    Returns:
        Int64 (rows, cols).
    """
    geometries = polygons.geometry
    if interior_buffer_m:
        geometries = geometries.buffer(-abs(interior_buffer_m))
    ids = np.arange(len(polygons)) if id_column is None else polygons[id_column].to_numpy()
    shapes = [(g, int(i)) for g, i in zip(geometries, ids) if g is not None and not g.is_empty]
    if not shapes:
        return np.full(grid.shape, -1, dtype=np.int64)
    return rasterize(
        shapes, out_shape=grid.shape, transform=grid.transform, fill=-1, all_touched=all_touched, dtype="int64"
    )


def zonal_statistics(
    id_raster: np.ndarray,
    values: np.ndarray,
    ids: Sequence[int],
    statistics: Sequence[str] = ("median",),
) -> pd.DataFrame:
    """Statistics of the finite pixels of each id.

    Args:
        id_raster: Ids, -1 outside.
        values: Raster of the same shape.
        ids: Ids of the output rows.
        statistics: Any of ``count``, ``sum``, ``mean``, ``median``, ``min``, ``max``, ``std``, ``p95``.

    Returns:
        One row per id, indexed by ``id``. NaN where an id has no pixel, 0 for ``count``.

    Raises:
        ValueError: Unknown statistic.
    """
    unknown = set(statistics) - set(_STATISTICS)
    if unknown:
        raise ValueError(f"unknown statistics {sorted(unknown)}, choose from {_STATISTICS}")
    flat_ids, flat = id_raster.ravel(), values.ravel()
    keep = (flat_ids >= 0) & np.isfinite(flat)
    grouped = pd.Series(flat[keep]).groupby(flat_ids[keep])
    index = pd.Index(ids, name="id")
    out = pd.DataFrame(index=index)
    for name in statistics:
        column = grouped.quantile(0.95) if name == "p95" else grouped.agg(name)
        out[name] = column.reindex(index, fill_value=0 if name == "count" else np.nan)
    return out


def _positions_by_id(id_raster: np.ndarray) -> dict[int, np.ndarray]:
    """Flat pixel positions of every id, found with one sort."""
    flat = id_raster.ravel()
    inside = np.nonzero(flat >= 0)[0]
    positions = inside[np.argsort(flat[inside], kind="stable")]
    ids, starts, counts = np.unique(flat[positions], return_index=True, return_counts=True)
    return {int(i): positions[s : s + c] for i, s, c in zip(ids, starts, counts)}


def zonal_majority(
    id_raster: np.ndarray,
    class_raster: np.ndarray,
    ids: Sequence[int],
    minimum_valid_pixels: int = 1,
) -> pd.DataFrame:
    """Most frequent class of each id and the second one.

    Ties go to the lowest class value.

    Args:
        id_raster: Ids, -1 outside.
        class_raster: Non-negative classes, negative where unclassified.
        ids: Ids of the output rows.
        minimum_valid_pixels: Ids with fewer classified pixels get no class.

    Returns:
        Columns ``majority``, ``majority_count``, ``majority_share``, ``second``, ``second_share``,
        ``valid_pixel_count``, ``total_pixel_count``, ``nodata_fraction``, indexed by ``id``.
        Missing classes are ``<NA>``.
    """
    flat = class_raster.ravel()
    positions = _positions_by_id(id_raster)
    rows = []
    for polygon_id in ids:
        here = positions.get(int(polygon_id), np.empty(0, dtype=np.int64))
        classes = flat[here]
        classes = classes[classes >= 0]
        total, valid = len(here), len(classes)
        row = {
            "majority": None, "majority_count": 0, "majority_share": 0.0,
            "second": None, "second_share": 0.0,
            "valid_pixel_count": valid, "total_pixel_count": total,
            "nodata_fraction": 1.0 - valid / total if total else 1.0,
        }
        if valid and valid >= minimum_valid_pixels:
            counts = np.bincount(classes.astype(np.int64))
            order = np.argsort(-counts, kind="stable")
            row.update(majority=int(order[0]), majority_count=int(counts[order[0]]))
            row["majority_share"] = row["majority_count"] / valid
            if len(order) > 1 and counts[order[1]] > 0:
                row.update(second=int(order[1]), second_share=float(counts[order[1]]) / valid)
        rows.append(row)
    frame = pd.DataFrame(rows, index=pd.Index(ids, name="id"))
    return frame.astype({"majority": "Int64", "second": "Int64"})


def sample_at_polygons(
    polygons: gpd.GeoDataFrame, raster: np.ndarray, grid: Grid
) -> pd.DataFrame:
    """Pixel value at one point of each polygon.

    The centroid is used. A centroid outside its polygon, or on a NaN pixel, is replaced by the
    representative point, and the other way round.

    Args:
        polygons: Polygons in any CRS.
        raster: (rows, cols) on ``grid``.
        grid: Grid of the raster.

    Returns:
        Columns ``value`` and ``sampling_method`` (``centroid``, ``point_on_surface`` or ``none``).
    """
    centroids = gpd.GeoSeries(shapely.centroid(polygons.geometry.array), index=polygons.index, crs=polygons.crs)
    surface = polygons.geometry.representative_point()
    outside = ~polygons.geometry.contains(centroids)
    centroids = centroids.to_crs(grid.crs)
    surface = surface.to_crs(grid.crs)
    values, methods = [], []
    for centroid, inner, is_outside in zip(centroids, surface, outside):
        tries = [(centroid, "centroid"), (inner, "point_on_surface")]
        value, method = np.nan, "none"
        for point, name in tries[::-1] if is_outside else tries:
            col, row = ~grid.transform * (point.x, point.y)
            row, col = int(row), int(col)
            if 0 <= row < grid.height and 0 <= col < grid.width and np.isfinite(raster[row, col]):
                value, method = float(raster[row, col]), name
                break
        values.append(value)
        methods.append(method)
    return pd.DataFrame({"value": values, "sampling_method": methods}, index=polygons.index)
