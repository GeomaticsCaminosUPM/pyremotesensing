"""Yearly median composites of many scenes. Needs the extra ``series``."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pystac
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from ..clouds import SCL_INVALID_AND_SNOW, qa_pixel_valid_mask, scl_valid_mask
from ..composites import composite
from .scaling import item_boa_offset, landsat_reflectance, sentinel2_boa_offset, sentinel2_reflectance
from .sensors import Sensor

if TYPE_CHECKING:
    import xarray as xr

LOGGER = logging.getLogger(__name__)


def _offsets_by_time(items: Sequence[pystac.Item], times: np.ndarray) -> np.ndarray:
    """Sentinel-2 offset of every loaded time step."""
    by_time: dict[np.datetime64, float] = {}
    for item in items:
        if item.datetime is None:
            continue
        key = np.datetime64(item.datetime.replace(tzinfo=None), "ns")
        by_time[key] = min(by_time.get(key, 0.0), item_boa_offset(item))
    out = np.zeros(len(times), dtype="float32")
    for i, time in enumerate(times):
        key = np.datetime64(time, "ns")
        date = np.datetime64(time, "D").astype(object)
        out[i] = by_time[key] if key in by_time else sentinel2_boa_offset(None, date)
    return out


def load_series(
    items: Sequence[pystac.Item],
    sensor: Sensor,
    area: BaseGeometry,
    bands: Sequence[str],
    resolution_m: float,
    epsg: int,
    scl_invalid: Sequence[int] = SCL_INVALID_AND_SNOW,
) -> "xr.Dataset":
    """Time series of reflectance on one grid, with clouds as NaN.

    Args:
        items: Signed scenes.
        sensor: Sensor of the scenes.
        area: Area in EPSG:4326.
        bands: Common band names.
        resolution_m: Pixel size.
        epsg: Metric CRS of the grid.
        scl_invalid: SCL classes to discard, for Sentinel-2.

    Returns:
        One variable per band over (time, y, x), loaded lazily. Unreadable assets are NaN.
    """
    import odc.stac

    assets = [sensor.asset(b) for b in bands] + [sensor.mask_band]
    loaded = odc.stac.load(
        items, bands=assets, crs=f"EPSG:{epsg}", resolution=resolution_m,
        geopolygon=mapping(area), chunks={"x": 512, "y": 512}, fail_on_error=False,
    )
    quality = loaded[sensor.mask_band]
    if sensor.name == "landsat":
        valid = quality.copy(data=qa_pixel_valid_mask(np.asarray(quality.values)))
    else:
        valid = quality.copy(data=scl_valid_mask(np.asarray(quality.values), scl_invalid))
        offsets = _offsets_by_time(items, loaded["time"].values)[:, None, None]
    out = {}
    for band in bands:
        data = loaded[sensor.asset(band)]
        values = np.asarray(data.values)
        if sensor.name == "landsat":
            scaled = landsat_reflectance(values)
        else:
            scaled = sentinel2_reflectance(values, offsets)
        out[band] = data.copy(data=scaled).where(valid)
    return loaded[[]].assign(out)


def annual_composites(
    items: Sequence[pystac.Item],
    sensor: Sensor,
    area: BaseGeometry,
    bands: Sequence[str],
    resolution_m: float,
    epsg: int,
    percentile: float | None = None,
    minimum_observations: int = 2,
) -> dict[int, "xr.Dataset"]:
    """One cloud free composite per calendar year.

    Args:
        items: Signed scenes, see :func:`~pyremotesensing.catalog.search_items`.
        sensor: Sensor of the scenes.
        area: Area in EPSG:4326.
        bands: Common band names.
        resolution_m: Pixel size.
        epsg: Metric CRS of the grid.
        percentile: Percentile instead of the median.
        minimum_observations: Clear observations of the first band needed by a pixel.

    Returns:
        ``{year: dataset (y, x)}``. ``attrs["n_scenes"]`` is the number of dates used. Years
        without enough observations are left out.
    """
    if not items:
        return {}
    series = load_series(items, sensor, area, bands, resolution_m, epsg)
    years = series["time"].dt.year.values
    out: dict[int, "xr.Dataset"] = {}
    for year in np.unique(years):
        part = series.isel(time=np.flatnonzero(years == year))
        clear = np.isfinite(part[bands[0]].values).sum(axis=0) >= minimum_observations
        if not clear.any():
            LOGGER.warning("%d (%s): too few clear observations", year, sensor.name)
            continue
        image = part.isel(time=0, drop=True)
        for band in bands:
            values = composite(part[band].values, percentile)
            image[band] = (("y", "x"), np.where(clear, values, np.nan).astype(values.dtype))
        image.attrs["n_scenes"] = int(part.sizes["time"])
        out[int(year)] = image
    return out
