import numpy as np
import pytest

from pyremotesensing import sharpening


def inputs():
    rng = np.random.default_rng(0)
    ms = rng.uniform(0.1, 0.4, (4, 20, 20)).astype(np.float32)
    mask = np.ones((20, 20), dtype=bool)
    mask[0, 0] = False
    return ms, rng.uniform(0.1, 0.5, (20, 20)).astype(np.float32), mask


def test_shape_and_nodata():
    ms, high, mask = inputs()
    result = sharpening.gram_schmidt_sharpening(ms, high, mask)
    assert result.fused.shape == ms.shape
    assert np.isnan(result.fused[:, ~mask]).all()


def test_pan_as_high_band_returns_the_image():
    ms, _, _ = inputs()
    mask = np.ones((20, 20), bool)
    result = sharpening.gram_schmidt_sharpening(ms, sharpening.synthetic_pan(ms), mask)
    assert np.allclose(result.fused, ms, atol=1e-6)


def test_shape_error():
    ms, high, mask = inputs()
    with pytest.raises(ValueError):
        sharpening.gram_schmidt_sharpening(ms, high[:5], mask)


def test_match_histogram():
    out = sharpening.match_histogram(np.array([3.0, 1.0, 2.0]), np.array([10.0, 20.0, 30.0]))
    assert out.tolist() == [30, 10, 20]


def test_quality_of_identical_images():
    ms, _, _ = inputs()
    report = sharpening.band_quality(ms, ms)
    assert np.allclose(report.correlation, 1) and (report.rmse == 0).all()
    assert sharpening.spectral_angle(ms, 2 * ms) == pytest.approx(0, abs=1e-3)
