"""Find Sentinel-2 bands by name in a product on disk.

A product is a ``.SAFE`` folder, a folder with one file per band, or a multiband GeoTIFF whose
band descriptions are band names.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

from ..raster import Grid
from .sensors import SENTINEL2_RESOLUTION_M

_BAND = re.compile(r"(B0[1-9]|B1[0-2]|B8A)", re.IGNORECASE)
_SUFFIXES = {".jp2", ".tif", ".tiff"}


@dataclass(frozen=True)
class BandSource:
    """One band on disk.

    Attributes:
        name: Band name such as ``B04``.
        path: File.
        band_index: 1-based band in the file.
        resolution_m: Native resolution.
    """

    name: str
    path: Path
    band_index: int
    resolution_m: float


def _source(name: str, path: Path, index: int) -> BandSource:
    """Source with the native resolution of its name."""
    return BandSource(name, path, index, float(SENTINEL2_RESOLUTION_M.get(name, 10)))


def discover_bands(product: str | Path) -> dict[str, BandSource]:
    """All bands of a product.

    Args:
        product: Folder or multiband GeoTIFF.

    Returns:
        ``{band name: source}``.

    Raises:
        FileNotFoundError: The path does not exist.
    """
    path = Path(product)
    if not path.exists():
        raise FileNotFoundError(f"Sentinel-2 product not found: {path}")
    found: dict[str, BandSource] = {}
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            match = _BAND.search(file.stem)
            if file.suffix.lower() in _SUFFIXES and match:
                name = match.group(1).upper()
                found.setdefault(name, _source(name, file, 1))
        return found
    with rasterio.open(path) as src:
        for index, description in enumerate(src.descriptions, start=1):
            match = _BAND.search(description or "")
            if match:
                name = match.group(1).upper()
                found.setdefault(name, _source(name, path, index))
    return found


def select_bands(
    available: dict[str, BandSource], requested: Sequence[str], excluded: Sequence[str] = ()
) -> list[BandSource]:
    """Requested bands in the requested order.

    Args:
        available: Result of :func:`discover_bands`.
        requested: Band names.
        excluded: Band names that are not allowed.

    Returns:
        The sources.

    Raises:
        ValueError: A requested band is excluded or missing.
    """
    banned = {name.upper() for name in excluded}
    selected, missing = [], []
    for name in (n.upper() for n in requested):
        if name in banned:
            raise ValueError(f"band {name} is excluded and cannot be used")
        if name in available:
            selected.append(available[name])
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"bands not in the product: {missing}")
    return selected


def read_band(source: BandSource) -> tuple[np.ndarray, Grid, float | None]:
    """Read one band as float32.

    Args:
        source: Band.

    Returns:
        Array, grid and NoData value.
    """
    with rasterio.open(source.path) as src:
        array = src.read(source.band_index).astype(np.float32)
        return array, Grid(src.crs, src.transform, src.width, src.height), src.nodata
