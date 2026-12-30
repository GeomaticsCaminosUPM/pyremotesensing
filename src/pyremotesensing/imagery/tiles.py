"""Orthophoto mosaic from web map tiles.

The caller is responsible for the terms of use of the tile provider.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path

import mercantile
import numpy as np
import requests
from PIL import Image
from rasterio.transform import Affine

from ..raster import write_geotiff

LOGGER = logging.getLogger(__name__)

TILE_SIZE = 256
WEB_MERCATOR = "EPSG:3857"
ESRI_WORLD_IMAGERY = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
_HALF_CIRCUMFERENCE = 20037508.34
_GROUND_RESOLUTION_Z0 = 156543.03392804097  # metres per pixel at zoom 0 on the equator
_REFUSALS = (401, 403, 429)


def tiles_covering(bbox: Sequence[float], zoom: int) -> list[tuple[int, int, int]]:
    """Tiles of a zoom level that cover a box.

    Args:
        bbox: (west, south, east, north) in degrees.
        zoom: Zoom level.

    Returns:
        Sorted (x, y, z).
    """
    return sorted((t.x, t.y, t.z) for t in mercantile.tiles(*bbox, [zoom]))


def zoom_for_resolution(resolution_m: float, latitude: float) -> int:
    """Zoom level whose pixel size is closest to a target.

    Args:
        resolution_m: Wanted pixel size.
        latitude: Latitude in degrees.

    Returns:
        Zoom from 0 to 20.
    """
    cosine = math.cos(math.radians(latitude))
    return min(range(21), key=lambda z: abs(_GROUND_RESOLUTION_Z0 * cosine / 2**z - resolution_m))


def zoom_within_budget(bbox: Sequence[float], zoom: int, max_tiles: int = 4000) -> int:
    """Lower a zoom level until the box needs at most ``max_tiles`` tiles.

    Args:
        bbox: (west, south, east, north) in degrees.
        zoom: Wanted zoom.
        max_tiles: Largest number of tiles.

    Returns:
        The zoom level.
    """
    while zoom > 0 and len(tiles_covering(bbox, zoom)) > max_tiles:
        zoom -= 1
    return zoom


def _web_mercator(lon: float, lat: float) -> tuple[float, float]:
    """Longitude and latitude to Web Mercator metres."""
    x = lon * _HALF_CIRCUMFERENCE / 180.0
    y = math.log(math.tan((90 + lat) * math.pi / 360.0)) / (math.pi / 180.0)
    return x, y * _HALF_CIRCUMFERENCE / 180.0


def mosaic_tile_images(
    images: dict[tuple[int, int], np.ndarray], xs: Sequence[int], ys: Sequence[int], zoom: int
) -> tuple[np.ndarray, Affine]:
    """Put tile images side by side with their Web Mercator transform.

    Args:
        images: ``{(x, y): (3, 256, 256)}``.
        xs: Sorted tile columns.
        ys: Sorted tile rows.
        zoom: Zoom level.

    Returns:
        Uint8 (3, rows, cols) and the transform.
    """
    mosaic = np.zeros((3, len(ys) * TILE_SIZE, len(xs) * TILE_SIZE), dtype=np.uint8)
    for (x, y), image in images.items():
        col, row = list(xs).index(x) * TILE_SIZE, list(ys).index(y) * TILE_SIZE
        mosaic[:, row : row + TILE_SIZE, col : col + TILE_SIZE] = image
    bounds = mercantile.bounds(xs[0], ys[0], zoom)
    origin_x, origin_y = _web_mercator(bounds.west, bounds.north)
    next_x, _ = _web_mercator(mercantile.bounds(xs[0] + 1, ys[0], zoom).west, bounds.north)
    pixel = (next_x - origin_x) / TILE_SIZE
    return mosaic, Affine(pixel, 0.0, origin_x, 0.0, -pixel, origin_y)


def _fetch(
    session: requests.Session, url: str, cache_dir: Path | None, pause_s: float, attempts: int = 3
) -> bytes | None:
    """One tile, from the cache or the web. Stops when the site refuses."""
    cached = cache_dir / hashlib.sha1(url.encode()).hexdigest() if cache_dir else None
    if cached and cached.exists():
        return cached.read_bytes()
    for attempt in range(attempts):
        time.sleep(max(pause_s, 0.5) * (attempt + 1) if attempt else pause_s)
        try:
            response = session.get(url, timeout=20)
        except requests.RequestException as error:
            LOGGER.warning("tile request failed: %s", error)
            continue
        if response.status_code in _REFUSALS:
            raise RuntimeError(f"the tile server refused the request with status {response.status_code}")
        if response.ok:
            if cached:
                partial = cached.with_suffix(".part")
                partial.write_bytes(response.content)
                partial.replace(cached)
            return response.content
    return None


def download_tiles(
    bbox: Sequence[float],
    zoom: int,
    output_path: str | Path,
    url_template: str = ESRI_WORLD_IMAGERY,
    cache_dir: str | Path | None = None,
    pause_s: float = 0.5,
    allow_missing: bool = False,
) -> Path:
    """Write the RGB tiles of a box as one GeoTIFF in Web Mercator.

    Args:
        bbox: (west, south, east, north) in degrees.
        zoom: Zoom level.
        output_path: Destination GeoTIFF.
        url_template: Address with ``{x}``, ``{y}``, ``{z}`` or ``{quadkey}``.
        cache_dir: Folder that keeps the tiles.
        pause_s: Pause before each request. A repeated request waits at least 1 second.
        allow_missing: Leave failed tiles black instead of raising.

    Returns:
        The path. The mosaic covers whole tiles.

    Raises:
        RuntimeError: A tile is missing, or the server refuses.
    """
    tiles = tiles_covering(bbox, zoom)
    if not tiles:
        raise ValueError(f"no tiles cover {tuple(bbox)}")
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "pyremotesensing"
    images, missing = {}, []
    for x, y, z in tiles:
        url = url_template.format(x=x, y=y, z=z, quadkey=mercantile.quadkey(x, y, z))
        content = _fetch(session, url, cache, pause_s)
        if content is None:
            missing.append((x, y, z))
            continue
        image = Image.open(io.BytesIO(content)).convert("RGB")
        images[(x, y)] = np.moveaxis(np.array(image, dtype=np.uint8), -1, 0)
    if missing and (not allow_missing or not images):
        raise RuntimeError(f"{len(missing)} of {len(tiles)} tiles failed, for example {missing[0]}")
    if missing:
        LOGGER.warning("%d of %d tiles are missing and black", len(missing), len(tiles))
    xs, ys = sorted({t[0] for t in tiles}), sorted({t[1] for t in tiles})
    mosaic, transform = mosaic_tile_images(images, xs, ys, zoom)
    return write_geotiff(output_path, mosaic, transform, WEB_MERCATOR, band_names=["red", "green", "blue"])
