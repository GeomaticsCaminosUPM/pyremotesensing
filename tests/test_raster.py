import numpy as np
from shapely.geometry import box

from pyremotesensing import raster


def test_grid_is_snapped_and_padded():
    grid = raster.grid_from_bounds((12, 8, 31, 29), "EPSG:32619", 10, margin=1)
    assert grid.bounds == (10, 0, 40, 30)
    assert grid.shape == (3, 3)


def test_utm_epsg_by_hemisphere():
    assert raster.utm_epsg(box(-71.2, 42.3, -71.0, 42.4)) == 32619
    assert raster.utm_epsg(box(-80, -2, -79, -1)) == 32717


def test_geotiff_round_trip_and_rgb_order(tmp_path, grid):
    data = np.arange(48, dtype="uint16").reshape(3, 4, 4)
    path = raster.write_geotiff(tmp_path / "a.tif", data, grid.transform, grid.crs, band_names=["blue", "green", "red"])
    array, read_grid, nodata = raster.read_stack(path)
    assert np.array_equal(array, data) and read_grid == grid and nodata is None
    rgb, _, _ = raster.read_rgb(path)
    assert np.array_equal(rgb[0], data[2])
    assert raster.single_band(rgb, "blue")[0, 0] == data[0, 0, 0]


def test_read_rgb_window(tmp_path, grid):
    data = np.arange(48, dtype="uint8").reshape(3, 4, 4)
    path = raster.write_geotiff(tmp_path / "a.tif", data, grid.transform, grid.crs)
    rgb, window_grid, _ = raster.read_rgb(path, bounds=(300010, 4700010, 300030, 4700030))
    assert window_grid.shape == (2, 2)
    assert np.array_equal(rgb[0], data[0, 1:3, 1:3])


def test_valid_mask():
    array = np.array([[[1.0, np.nan, 0.0]], [[1.0, 1.0, 1.0]]])
    assert raster.valid_mask(array, nodata=0).tolist() == [[True, False, False]]
