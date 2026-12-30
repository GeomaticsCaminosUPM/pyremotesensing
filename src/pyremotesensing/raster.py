"""Grids, and reading and writing of georeferenced rasters."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.transform import Affine
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry.base import BaseGeometry

_RGB_NAMES: dict[str, tuple[str, ...]] = {
    "red": ("red", "r", "band_1", "b1"),
    "green": ("green", "g", "band_2", "b2"),
    "blue": ("blue", "b", "band_3", "b3"),
}
_LUMINANCE = (0.2126, 0.7152, 0.0722)  # ITU-R BT.709


@dataclass(frozen=True)
class Grid:
    """A regular raster grid.

    Attributes:
        crs: Coordinate reference system.
        transform: Affine geotransform.
        width: Number of columns.
        height: Number of rows.
    """

    crs: CRS
    transform: Affine
    width: int
    height: int

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns)."""
        return self.height, self.width

    @property
    def resolution(self) -> tuple[float, float]:
        """(x, y) pixel size in CRS units."""
        return abs(self.transform.a), abs(self.transform.e)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(left, bottom, right, top)."""
        left, top = self.transform.c, self.transform.f
        return left, top + self.height * self.transform.e, left + self.width * self.transform.a, top


def grid_from_bounds(
    bounds: tuple[float, float, float, float], crs: CRS | str, resolution: float, margin: float = 0.0
) -> Grid:
    """Grid that covers some bounds, snapped to multiples of the pixel size.

    Args:
        bounds: (left, bottom, right, top) in ``crs``.
        crs: Grid CRS.
        resolution: Pixel size in CRS units.
        margin: Extra distance added on every side, in CRS units.

    Returns:
        The grid.
    """
    left, bottom, right, top = bounds
    left = np.floor((left - margin) / resolution) * resolution
    bottom = np.floor((bottom - margin) / resolution) * resolution
    right = np.ceil((right + margin) / resolution) * resolution
    top = np.ceil((top + margin) / resolution) * resolution
    width = max(int(round((right - left) / resolution)), 1)
    height = max(int(round((top - bottom) / resolution)), 1)
    transform = Affine(resolution, 0.0, left, 0.0, -resolution, top)
    return Grid(CRS.from_user_input(crs), transform, width, height)


def transform_from_centers(x: np.ndarray, y: np.ndarray, resolution: float | None = None) -> Affine:
    """Geotransform of a grid given by its pixel centre coordinates.

    Args:
        x: Column centres, ascending.
        y: Row centres, in row order.
        resolution: Pixel size, needed only when an axis has one value.

    Returns:
        The affine transform.

    Raises:
        ValueError: An axis has one value and ``resolution`` is missing.
    """
    if (len(x) < 2 or len(y) < 2) and resolution is None:
        raise ValueError("resolution is needed for an axis with one pixel")
    res_x = abs(float(x[1] - x[0])) if len(x) > 1 else resolution
    res_y = abs(float(y[1] - y[0])) if len(y) > 1 else resolution
    step_y = -res_y if y[0] > (y[-1] if len(y) > 1 else y[0]) else res_y
    return Affine(res_x, 0.0, x[0] - res_x / 2.0, 0.0, step_y, y[0] + res_y / 2.0)


def utm_epsg(geometry: BaseGeometry) -> int:
    """UTM EPSG code of the zone of the centroid of a geometry.

    Args:
        geometry: Geometry in EPSG:4326.

    Returns:
        326xx in the north, 327xx in the south.
    """
    centroid = geometry.centroid
    zone = min(max(int(math.floor((centroid.x + 180.0) / 6.0) + 1), 1), 60)
    return (32600 if centroid.y >= 0 else 32700) + zone


def write_geotiff(
    path: str | Path,
    array: np.ndarray,
    transform: Affine,
    crs: CRS | str,
    nodata: float | None = None,
    band_names: Sequence[str] | None = None,
    dtype: str | None = None,
) -> Path:
    """Write a tiled, compressed GeoTIFF.

    Args:
        path: Destination file.
        array: (bands, rows, cols) or (rows, cols).
        transform: Geotransform.
        crs: CRS.
        nodata: NoData value of the file.
        band_names: Band descriptions.
        dtype: Output dtype, by default the dtype of the array.

    Returns:
        The path.
    """
    data = array if array.ndim == 3 else array[np.newaxis]
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "count": data.shape[0], "height": data.shape[1], "width": data.shape[2],
        "dtype": dtype or data.dtype.name, "crs": crs, "transform": transform,
        "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate",
    }
    if nodata is not None:
        profile["nodata"] = nodata
    partial = destination.with_name(destination.name + ".part")
    with rasterio.open(partial, "w", **profile) as dst:
        dst.write(data.astype(profile["dtype"]))
        for index, name in enumerate(band_names or [], start=1):
            dst.set_band_description(index, name)
    partial.replace(destination)
    return destination


def read_stack(path: str | Path) -> tuple[np.ndarray, Grid, float | None]:
    """Read all bands as float32.

    Args:
        path: Raster file.

    Returns:
        Array (bands, rows, cols), its grid and the NoData value of the file.
    """
    with rasterio.open(path) as src:
        return src.read().astype(np.float32), Grid(src.crs, src.transform, src.width, src.height), src.nodata


def read_band_names(path: str | Path) -> list[str]:
    """Band descriptions, with ``band_N`` where a band has none.

    Args:
        path: Raster file.

    Returns:
        One name per band.
    """
    with rasterio.open(path) as src:
        return [d or f"band_{i}" for i, d in enumerate(src.descriptions, start=1)]


def iter_windows(path: str | Path, tile_size: int = 2048) -> Iterator[Window]:
    """Square windows that cover a raster.

    Args:
        path: Raster file.
        tile_size: Side in pixels.

    Yields:
        Windows in row order.
    """
    with rasterio.open(path) as src:
        height, width = src.height, src.width
    for row in range(0, height, tile_size):
        for col in range(0, width, tile_size):
            yield Window(col, row, min(tile_size, width - col), min(tile_size, height - row))


def valid_mask(array: np.ndarray, nodata: float | None = None) -> np.ndarray:
    """Pixels that are finite and not NoData in every band.

    Args:
        array: (bands, rows, cols).
        nodata: NoData value, if any.

    Returns:
        Boolean (rows, cols).
    """
    mask = np.all(np.isfinite(array), axis=0)
    return mask if nodata is None else mask & np.all(array != nodata, axis=0)


def rgb_band_indices(path: str | Path) -> dict[str, int]:
    """1-based indices of the red, green and blue bands of an image.

    Colour interpretation is used first, then band descriptions, then the first three bands.

    Args:
        path: Image file.

    Returns:
        ``{"red": i, "green": j, "blue": k}``.

    Raises:
        ValueError: The image has fewer than three bands.
    """
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"an RGB image needs 3 bands, {path} has {src.count}")
        colors = list(src.colorinterp)
        descriptions = [(d or "").lower() for d in src.descriptions]
    mapping = {
        name: colors.index(ColorInterp[name]) + 1 for name in _RGB_NAMES if ColorInterp[name] in colors
    }
    if len(mapping) == 3:
        return mapping
    mapping = {}
    for name, hints in _RGB_NAMES.items():
        for index, description in enumerate(descriptions, start=1):
            if description in hints:
                mapping[name] = index
                break
    return mapping if len(mapping) == 3 else {"red": 1, "green": 2, "blue": 3}


def read_rgb(
    path: str | Path,
    bounds: tuple[float, float, float, float] | None = None,
    bounds_crs: CRS | str | None = None,
) -> tuple[np.ndarray, Grid, float | None]:
    """Read the red, green and blue bands, optionally only a window.

    Args:
        path: Image file.
        bounds: (left, bottom, right, top) of the window.
        bounds_crs: CRS of ``bounds``, by default the CRS of the image.

    Returns:
        Float32 (3, rows, cols) in R, G, B order, its grid and the NoData value.
    """
    mapping = rgb_band_indices(path)
    order = [mapping["red"], mapping["green"], mapping["blue"]]
    with rasterio.open(path) as src:
        window = Window(0, 0, src.width, src.height)
        if bounds is not None:
            if bounds_crs is not None:
                bounds = transform_bounds(CRS.from_user_input(bounds_crs), src.crs, *bounds)
            window = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
            window = window.intersection(Window(0, 0, src.width, src.height))
        array = src.read(order, window=window).astype(np.float32)
        transform = src.window_transform(window)
        grid = Grid(src.crs, transform, array.shape[2], array.shape[1])
        return array, grid, src.nodata


def single_band(rgb: np.ndarray, band: str = "red") -> np.ndarray:
    """One high resolution band from an RGB image.

    Args:
        rgb: (3, rows, cols) in R, G, B order.
        band: ``red``, ``green``, ``blue`` or ``luminance``.

    Returns:
        Float32 (rows, cols).

    Raises:
        ValueError: Unknown band name.
    """
    names = ("red", "green", "blue")
    if band in names:
        return rgb[names.index(band)].astype(np.float32)
    if band == "luminance":
        return np.tensordot(np.array(_LUMINANCE, np.float32), rgb.astype(np.float32), axes=(0, 0))
    raise ValueError(f"band must be red, green, blue or luminance, got {band!r}")
