import numpy as np
from rasterio.transform import Affine

from pyremotesensing import resample
from pyremotesensing.raster import Grid


def test_nearest_upsampling_repeats_pixels(grid):
    fine = Grid(grid.crs, Affine(5, 0, 300000, 0, -5, 4700040), 8, 8)
    mask = np.zeros((4, 4), bool)
    mask[0, 0] = True
    out = resample.reproject_mask(mask, grid.transform, grid.crs, fine)
    assert out[:2, :2].all() and out.sum() == 4


def test_alignment(grid):
    nested = Grid(grid.crs, Affine(5, 0, 300010, 0, -5, 4700030), 4, 4)
    shifted = Grid(grid.crs, Affine(5, 0, 300003, 0, -5, 4700040), 4, 4)
    assert not resample.check_alignment(grid, nested).exceeds_half_pixel
    report = resample.check_alignment(grid, shifted)
    assert report.offset_x == 3 and report.exceeds_half_pixel
