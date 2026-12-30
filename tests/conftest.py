"""Small synthetic grids."""

import pytest
from rasterio.crs import CRS
from rasterio.transform import Affine

from pyremotesensing.raster import Grid

UTM = CRS.from_epsg(32619)


@pytest.fixture
def grid() -> Grid:
    """4 x 4 pixels of 10 m."""
    return Grid(UTM, Affine(10, 0, 300000, 0, -10, 4700040), 4, 4)
