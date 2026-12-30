"""Readers of images.

Modules:
    sensors: band names of Sentinel-2 and Landsat.
    scaling: digital numbers to surface reflectance.
    local: Sentinel-2 products on disk.
    mosaic: cloud optimised scenes of a catalogue over an area.
    series: yearly composites of many scenes (extra ``series``).
    tiles: orthophoto mosaics from web map tiles.
"""

from .local import BandSource, discover_bands, read_band, select_bands
from .mosaic import Mosaic, download_mosaic, mosaic_grid, mosaic_items
from .scaling import landsat_reflectance, sentinel2_boa_offset, sentinel2_reflectance, to_reflectance
from .sensors import LANDSAT, SENTINEL2, Sensor
from .tiles import download_tiles

__all__ = [
    "LANDSAT",
    "SENTINEL2",
    "BandSource",
    "Mosaic",
    "Sensor",
    "discover_bands",
    "download_mosaic",
    "download_tiles",
    "landsat_reflectance",
    "mosaic_grid",
    "mosaic_items",
    "read_band",
    "select_bands",
    "sentinel2_boa_offset",
    "sentinel2_reflectance",
    "to_reflectance",
]
