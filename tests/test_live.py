"""Real data of the Planetary Computer, run with ``pytest -m network``."""

import numpy as np
import pytest

from pyremotesensing import imagery, indices

BBOX = (-71.108, 42.357, -71.092, 42.367)  # Cambridge, Massachusetts


@pytest.mark.network
def test_sentinel2_mosaic_of_cambridge():
    out = imagery.download_mosaic(BBOX, "2023-06-01/2023-09-30", ["green", "red", "nir_broad", "swir1"])
    assert min(out.coverage.values()) > 0.99
    bands = dict(zip(out.bands, out.array))
    ndvi = indices.compute_index("ndvi", {"nir": bands["nir_broad"], "red": bands["red"]})
    assert -1 <= np.nanmedian(ndvi) <= 1 and np.nanmax(bands["red"]) < 2
