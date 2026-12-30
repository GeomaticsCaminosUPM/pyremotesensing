"""Digital numbers to surface reflectance."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pystac
import rasterio

SENTINEL2_QUANTIFICATION = 10000.0
#: Additive offset of processing baseline 04.00 and later, in digital numbers.
SENTINEL2_BOA_ADD_OFFSET = -1000.0
#: First sensing date of baseline 04.00, used when an item states no baseline.
SENTINEL2_OFFSET_START = datetime.date(2022, 1, 25)
LANDSAT_SCALE = 0.0000275
LANDSAT_OFFSET = -0.2


def sentinel2_boa_offset(processing_baseline: str | None, acquired: datetime.date | None = None) -> float:
    """Offset of one Sentinel-2 L2A scene, in digital numbers.

    Args:
        processing_baseline: ``s2:processing_baseline``, such as ``"05.10"``.
        acquired: Date, used without a baseline.

    Returns:
        -1000.0 for baseline 04.00 or later, else 0.0.
    """
    if processing_baseline:
        try:
            return SENTINEL2_BOA_ADD_OFFSET if float(processing_baseline) >= 4.0 else 0.0
        except ValueError:
            pass  # an unreadable baseline falls back to the date
    if acquired is not None and acquired >= SENTINEL2_OFFSET_START:
        return SENTINEL2_BOA_ADD_OFFSET
    return 0.0


def item_boa_offset(item: pystac.Item) -> float:
    """:func:`sentinel2_boa_offset` of a STAC item.

    Args:
        item: Sentinel-2 item.

    Returns:
        The offset.
    """
    return sentinel2_boa_offset(
        item.properties.get("s2:processing_baseline"), item.datetime.date() if item.datetime else None
    )


def sentinel2_reflectance(digital_numbers: np.ndarray, offset: float | np.ndarray) -> np.ndarray:
    """(DN + offset) / 10000, with DN 0 as NaN.

    Args:
        digital_numbers: Raw values.
        offset: Offset in digital numbers, broadcast over the array.

    Returns:
        Float32 reflectance.
    """
    data = digital_numbers.astype(np.float32)
    data = np.where(data > 0, data, np.nan)
    return ((data + np.float32(offset)) / np.float32(SENTINEL2_QUANTIFICATION)).astype(np.float32)


def landsat_reflectance(digital_numbers: np.ndarray) -> np.ndarray:
    """Landsat Collection 2 Level-2 reflectance, ``DN * 0.0000275 - 0.2``, with DN 0 as NaN.

    Args:
        digital_numbers: Raw values.

    Returns:
        Float32 reflectance.
    """
    data = digital_numbers.astype(np.float32)
    data = np.where(data > 0, data, np.nan).astype(np.float32)
    return data * LANDSAT_SCALE + LANDSAT_OFFSET


def detect_scale_factor(path: str | Path) -> float | None:
    """Scale factor stated in the metadata of a file.

    Args:
        path: Raster file.

    Returns:
        The factor, or ``None``.
    """
    with rasterio.open(path) as src:
        scales, tags = src.scales, src.tags()
    if scales and scales[0] not in (0.0, 1.0):
        return float(scales[0])
    for key in ("QUANTIFICATION_VALUE", "BOA_QUANTIFICATION_VALUE", "scale_factor"):
        if key in tags:
            try:
                value = float(tags[key])
            except ValueError:
                continue
            if value not in (0.0, 1.0):
                return 1.0 / value if value > 1.0 else value
    return None


def to_reflectance(array: np.ndarray, scale_factor: float | None = None, offset: float = 0.0) -> np.ndarray:
    """Reflectance from a file that may hold digital numbers or reflectance already.

    Without a factor, values above 10 are taken as Sentinel-2 digital numbers.

    Args:
        array: Band.
        scale_factor: Factor, see :func:`detect_scale_factor`.
        offset: Added before scaling.

    Returns:
        Float32 array.
    """
    data = array.astype(np.float32)
    if scale_factor is None:
        finite = data[np.isfinite(data)]
        if finite.size == 0 or float(finite.max()) <= 10.0:
            return data
        scale_factor = 1.0 / SENTINEL2_QUANTIFICATION
    return (data + offset) * np.float32(scale_factor)
