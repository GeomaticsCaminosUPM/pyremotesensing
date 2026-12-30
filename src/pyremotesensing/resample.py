"""Reprojection onto a common grid and co-registration checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject

from .raster import Grid

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlignmentReport:
    """Comparison of a coarse and a fine grid.

    Attributes:
        same_crs: Both grids share a CRS.
        offset_x: Distance from the fine origin to the nearest coarse pixel edge, in x.
        offset_y: The same in y.
        fine_pixel: Pixel size of the fine grid.
        exceeds_half_pixel: The offset is over half a fine pixel.
        messages: Problems found.
    """

    same_crs: bool
    offset_x: float
    offset_y: float
    fine_pixel: float
    exceeds_half_pixel: bool
    messages: tuple[str, ...]


def default_grid_for(source: Grid, target_crs: CRS | str, resolution: float) -> Grid:
    """Grid in another CRS that covers a source grid.

    Args:
        source: Source grid.
        target_crs: Destination CRS.
        resolution: Destination pixel size.

    Returns:
        The destination grid.
    """
    left, bottom, right, top = source.bounds
    crs = CRS.from_user_input(target_crs)
    transform, width, height = calculate_default_transform(
        source.crs, crs, source.width, source.height,
        left=min(left, right), bottom=min(bottom, top), right=max(left, right), top=max(bottom, top),
        resolution=resolution,
    )
    return Grid(crs, transform, int(width), int(height))


def reproject_array(
    array: np.ndarray,
    source_transform: Affine,
    source_crs: CRS,
    grid: Grid,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = None,
    dst_nodata: float = np.nan,
) -> np.ndarray:
    """Reproject one band onto a grid.

    Use bilinear for reflectance and nearest for classes. A finer grid adds no new detail.

    Args:
        array: (rows, cols).
        source_transform: Source geotransform.
        source_crs: Source CRS.
        grid: Destination grid.
        resampling: Resampling method.
        src_nodata: Source NoData value.
        dst_nodata: Value where there is no source data.

    Returns:
        Float32 array of the grid shape.
    """
    destination = np.full(grid.shape, dst_nodata, dtype=np.float32)
    reproject(
        source=array.astype(np.float32), destination=destination,
        src_transform=source_transform, src_crs=source_crs,
        dst_transform=grid.transform, dst_crs=grid.crs,
        src_nodata=src_nodata, dst_nodata=dst_nodata, resampling=resampling,
    )
    return destination


def reproject_stack(
    stack: np.ndarray,
    source: Grid,
    grid: Grid,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = None,
) -> np.ndarray:
    """Reproject every band of a stack onto a grid.

    Args:
        stack: (bands, rows, cols) on ``source``.
        source: Grid of the stack.
        grid: Destination grid.
        resampling: Resampling method.
        src_nodata: Source NoData value.

    Returns:
        Float32 (bands, grid rows, grid cols), NaN where there is no data.
    """
    return np.stack(
        [reproject_array(b, source.transform, source.crs, grid, resampling, src_nodata) for b in stack]
    )


def reproject_mask(mask: np.ndarray, source_transform: Affine, source_crs: CRS, grid: Grid) -> np.ndarray:
    """Reproject a boolean mask with nearest neighbour.

    Args:
        mask: Source mask.
        source_transform: Source geotransform.
        source_crs: Source CRS.
        grid: Destination grid.

    Returns:
        Boolean mask of the grid shape.
    """
    out = reproject_array(
        mask.astype(np.float32), source_transform, source_crs, grid,
        resampling=Resampling.nearest, dst_nodata=0.0,
    )
    return out > 0.5


def origin_offset(coarse: Grid, fine: Grid) -> tuple[float, float]:
    """Distance from the fine grid origin to the nearest coarse pixel edge.

    Args:
        coarse: Coarse grid.
        fine: Fine grid.

    Returns:
        (x, y) in CRS units, (0, 0) for nested grids.
    """
    offsets = []
    for pixel, delta in (
        (abs(coarse.transform.a), fine.transform.c - coarse.transform.c),
        (abs(coarse.transform.e), fine.transform.f - coarse.transform.f),
    ):
        remainder = delta % pixel
        offsets.append(float(min(remainder, pixel - remainder)))
    return offsets[0], offsets[1]


def check_alignment(coarse: Grid, fine: Grid) -> AlignmentReport:
    """Check that two grids can be combined, and log a warning for a large offset.

    Args:
        coarse: Coarse grid.
        fine: Fine grid.

    Returns:
        The report.
    """
    messages: list[str] = []
    same_crs = coarse.crs == fine.crs
    if not same_crs:
        messages.append(f"CRS mismatch: {coarse.crs} vs {fine.crs}")
    offset_x, offset_y = origin_offset(coarse, fine)
    fine_pixel = abs(fine.transform.a)
    exceeds = max(offset_x, offset_y) > 0.5 * fine_pixel
    if exceeds:
        message = f"grid offset ({offset_x:.2f}, {offset_y:.2f}) exceeds half a fine pixel ({0.5 * fine_pixel:.2f})"
        messages.append(message)
        LOGGER.warning(message)
    a, b = coarse.bounds, fine.bounds
    if not (min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])):
        messages.append("the two grids do not overlap")
    return AlignmentReport(same_crs, offset_x, offset_y, fine_pixel, exceeds, tuple(messages))
