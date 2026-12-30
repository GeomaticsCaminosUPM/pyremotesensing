"""Collections and common band names."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Sensor:
    """A sensor family in a STAC catalogue.

    Attributes:
        name: ``sentinel2`` or ``landsat``.
        collection: Collection id.
        bands: ``{common name: asset key}``.
        mask_band: Asset key of the quality band.
        excluded_platforms: Platforms without all the bands.
    """

    name: str
    collection: str
    bands: dict[str, str]
    mask_band: str
    excluded_platforms: tuple[str, ...] = ()

    def asset(self, band: str) -> str:
        """Asset key of a common name. Asset keys are returned unchanged."""
        return self.bands.get(band, band)


#: ``nir`` is B8A, the narrow band closest to Landsat. ``nir_broad`` is B08 at 10 m.
SENTINEL2 = Sensor(
    "sentinel2", "sentinel-2-l2a",
    {
        "coastal": "B01", "blue": "B02", "green": "B03", "red": "B04", "rededge1": "B05",
        "rededge2": "B06", "rededge3": "B07", "nir_broad": "B08", "nir": "B8A",
        "water_vapour": "B09", "swir1": "B11", "swir2": "B12",
    },
    "SCL",
)
#: Collection 2 Level-2. MSS platforms have no SWIR bands.
LANDSAT = Sensor(
    "landsat", "landsat-c2-l2",
    {"blue": "blue", "green": "green", "red": "red", "nir": "nir08", "swir1": "swir16", "swir2": "swir22"},
    "qa_pixel",
    ("landsat-1", "landsat-2", "landsat-3"),
)

#: Ground sampling distance of the Sentinel-2 bands, in metres.
SENTINEL2_RESOLUTION_M: dict[str, int] = {
    "B01": 60, "B02": 10, "B03": 10, "B04": 10, "B05": 20, "B06": 20, "B07": 20,
    "B08": 10, "B8A": 20, "B09": 60, "B10": 60, "B11": 20, "B12": 20,
}
