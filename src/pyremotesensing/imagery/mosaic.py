"""Mosaic of cloud optimised scenes over an area.

Only the window of the area is read from each file. An area can cross several tiles, so scenes
are placed on one grid and gaps are filled from the next scene.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pystac
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from ..catalog import best_per_tile, open_catalog, search_items, sign_href, sign_item
from ..raster import Grid, write_geotiff
from .scaling import LANDSAT_OFFSET, LANDSAT_SCALE, SENTINEL2_QUANTIFICATION, item_boa_offset
from .sensors import SENTINEL2, SENTINEL2_RESOLUTION_M, Sensor

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Mosaic:
    """A mosaic of surface reflectance.

    Attributes:
        array: Float32 (bands, rows, cols), NaN without data.
        bands: Names of the bands.
        grid: Grid.
        coverage: ``{band: share of the grid with data}``.
        items: Ids of the scenes searched, in the order used.
    """

    array: np.ndarray
    bands: list[str]
    grid: Grid
    coverage: dict[str, float]
    items: list[str]


def mosaic_grid(item: pystac.Item, asset: str, bbox: Sequence[float]) -> Grid:
    """Grid over a bounding box with the CRS and pixel size of one asset.

    Args:
        item: Reference scene.
        asset: Asset that sets the pixel size.
        bbox: (west, south, east, north) in EPSG:4326.

    Returns:
        The grid. It covers the box even when the scene does not.
    """
    with rasterio.open(sign_item(item).assets[asset].href) as src:
        crs, pixel = src.crs, abs(src.transform.a)
    west, south, east, north = transform_bounds("EPSG:4326", crs, *bbox)
    width = max(int(np.ceil((east - west) / pixel)), 1)
    height = max(int(np.ceil((north - south) / pixel)), 1)
    return Grid(crs, Affine(pixel, 0.0, west, 0.0, -pixel, north), width, height)


def _read_on_grid(href: str, grid: Grid, resampling: Resampling) -> np.ndarray:
    """Window of one asset warped onto the grid, NaN without data."""
    with rasterio.open(href) as src:
        with WarpedVRT(
            src, crs=grid.crs, transform=grid.transform, width=grid.width, height=grid.height,
            resampling=resampling, src_nodata=src.nodata if src.nodata is not None else 0,
            nodata=np.nan, dtype="float32",
        ) as vrt:
            return vrt.read(1)


def _to_reflectance(array: np.ndarray, item: pystac.Item, sensor: Sensor) -> np.ndarray:
    """Scale the digital numbers of one scene."""
    if sensor.name == "sentinel2":
        return (array + np.float32(item_boa_offset(item))) * np.float32(1.0 / SENTINEL2_QUANTIFICATION)
    return array * np.float32(LANDSAT_SCALE) + np.float32(LANDSAT_OFFSET)


def mosaic_items(
    items: Sequence[pystac.Item],
    bands: Sequence[str],
    grid: Grid,
    sensor: Sensor = SENTINEL2,
    resampling: Resampling = Resampling.bilinear,
) -> Mosaic:
    """Fill a grid with the scenes in the order given.

    Args:
        items: Scenes, best first.
        bands: Common names or asset keys.
        grid: Target grid.
        sensor: Sensor of the scenes.
        resampling: Resampling of the reflectance bands.

    Returns:
        The mosaic.

    Raises:
        ValueError: A scene lacks a band.
    """
    for item in items:
        missing = [b for b in bands if sensor.asset(b) not in item.assets]
        if missing:
            raise ValueError(f"scene {item.id} has no bands {missing}")
    layers, coverage = [], {}
    for band in bands:
        asset = sensor.asset(band)
        mosaic = np.full(grid.shape, np.nan, dtype=np.float32)
        filled = np.zeros(grid.shape, dtype=bool)
        for item in items:
            if filled.all():
                break
            array = _read_on_grid(sign_href(item.assets[asset].href), grid, resampling)
            array = np.where(array > 0, array, np.nan).astype(np.float32)
            array = _to_reflectance(array, item, sensor)
            fill = np.isfinite(array) & ~filled
            mosaic[fill] = array[fill]
            filled |= fill
        layers.append(mosaic)
        coverage[band] = float(filled.mean())
    return Mosaic(np.stack(layers), list(bands), grid, coverage, [i.id for i in items])


def download_mosaic(
    bbox: Sequence[float],
    dates: str,
    bands: Sequence[str],
    sensor: Sensor = SENTINEL2,
    max_cloud_cover: float = 20.0,
    scenes_per_tile: int = 1,
    max_scenes: int | None = None,
    minimum_coverage: float = 0.99,
    require_coverage: bool = False,
    output_path: str | Path | None = None,
    catalog: pystac_client.Client | None = None,
) -> Mosaic:
    """Least cloudy mosaic of an area.

    Clouds are not masked. The scenes are chosen by their cloud cover.

    Args:
        bbox: (west, south, east, north) in EPSG:4326.
        dates: STAC date range, such as ``"2023-06-01/2023-08-31"``.
        bands: Common names or asset keys.
        sensor: ``SENTINEL2`` or ``LANDSAT``.
        max_cloud_cover: Largest accepted scene cloud cover, in percent.
        scenes_per_tile: Scenes of each tile, more of them close gaps.
        max_scenes: Upper number of scenes, none by default.
        minimum_coverage: Share of the area that every band should cover.
        require_coverage: Raise instead of warn below that share.
        output_path: Also write a GeoTIFF here.
        catalog: STAC client, the Planetary Computer by default.

    Returns:
        The mosaic. The grid has the finest pixel size of the requested bands.

    Raises:
        RuntimeError: No scene is found, or the coverage is required and not reached.
    """
    catalog = catalog or open_catalog()
    found = search_items(
        catalog, sensor.collection, bbox, dates, max_cloud_cover,
        excluded_platforms=sensor.excluded_platforms,
    )
    items = best_per_tile(found, scenes_per_tile, max_scenes)
    if not items:
        raise RuntimeError(f"no {sensor.collection} scene for bbox={tuple(bbox)}, {dates}")
    finest = min(bands, key=lambda b: SENTINEL2_RESOLUTION_M.get(sensor.asset(b), 30))
    grid = mosaic_grid(items[0], sensor.asset(finest), bbox)
    result = mosaic_items(items, bands, grid, sensor)
    low = {b: round(c, 3) for b, c in result.coverage.items() if c < minimum_coverage}
    if low:
        message = f"coverage below {minimum_coverage}: {low}, with {len(items)} scenes"
        if require_coverage:
            raise RuntimeError(message)
        LOGGER.warning(message)
    if output_path is not None:
        write_geotiff(output_path, result.array, grid.transform, grid.crs, float("nan"), result.bands)
    return result
