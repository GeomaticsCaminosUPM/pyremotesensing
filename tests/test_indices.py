import numpy as np
import pytest

from pyremotesensing import indices


def bands():
    values = {"blue": 0.1, "green": 0.2, "red": 0.3, "nir": 0.4, "swir1": 0.6, "swir2": 0.2}
    return {k: np.array([v]) for k, v in values.items()}


@pytest.mark.parametrize(
    "name, expected",
    [("ndvi", 1 / 7), ("mndwi", -0.5), ("ndbi", 0.2), ("ui", -1 / 3), ("vrnir_bi", -1 / 7),
     ("vgnir_bi", -1 / 3), ("clay_ratio", 3.0), ("brightness", 0.2), ("swir_albedo", 0.4)],
)
def test_values(name, expected):
    assert indices.compute_index(name, bands())[0] == pytest.approx(expected)


def test_ibi():
    a, b = 2 * 0.6 / 1.0, 0.4 / 0.7 + 0.2 / 0.8
    assert indices.compute_index("ibi", bands())[0] == pytest.approx((a - b) / (a + b))


def test_zero_denominator_is_nan_and_clip():
    zero = {"nir": np.array([0.0, 0.3]), "red": np.array([0.0, -0.1])}
    out = indices.compute_index("ndvi", zero, clip=True)
    assert np.isnan(out[0]) and out[1] == 1


def test_positive_only_and_minimum_reflectance():
    negative = {"nir": np.array([-0.3]), "red": np.array([0.1])}
    assert np.isnan(indices.compute_index("ndvi", negative, positive_only=True)[0])
    dark = {"swir1": np.array([0.02]), "swir2": np.array([0.2])}
    assert np.isnan(indices.compute_index("clay_ratio", dark, minimum_reflectance=0.03)[0])


def test_flatness_and_errors():
    flat = indices.compute_index("spectral_flatness", {"a": np.array([0.2]), "b": np.array([0.4])})
    assert flat[0] == pytest.approx(1 / 3)
    with pytest.raises(KeyError):
        indices.compute_index("ndvi", {"nir": np.array([1.0])})
