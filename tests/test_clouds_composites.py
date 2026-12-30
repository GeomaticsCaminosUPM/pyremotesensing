import numpy as np

from pyremotesensing import clouds, composites


def test_scl_and_qa_masks():
    assert clouds.scl_valid_mask(np.array([0, 4, 9, 11])).tolist() == [False, True, False, True]
    assert clouds.scl_valid_mask(np.array([11]), clouds.SCL_INVALID_AND_SNOW).tolist() == [False]
    qa = np.array([1 << 6, 1 << 3, 1 << 0], dtype="uint16")
    assert clouds.qa_pixel_valid_mask(qa).tolist() == [True, False, False]


def test_median_needs_observations():
    stack = np.array([[[1.0, 5.0]], [[3.0, np.nan]], [[8.0, np.nan]]], dtype="float32")
    out = composites.composite(stack, minimum_observations=2)
    assert out[0, 0] == 3 and np.isnan(out[0, 1])
    assert composites.composite(stack, percentile=100)[0, 0] == 8


def test_periods_without_data_are_left_out():
    stack = np.array([[[1.0]], [[3.0]], [[np.nan]]])
    out = composites.composites_by_period(stack, np.array([2020, 2020, 2021]))
    assert list(out) == [2020] and out[2020][0, 0] == 2
