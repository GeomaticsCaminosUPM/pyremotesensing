import datetime

import geopandas as gpd
import numpy as np
import pystac
import pytest
from rasterio.transform import Affine
from shapely.geometry import box, mapping

from pyremotesensing import raster
from pyremotesensing.imagery import SENTINEL2, series


def scene(folder, index, when, value, scl):
    footprint = box(-71.7, 42.2, -71.0, 42.6)
    item = pystac.Item(f"s{index}", mapping(footprint), list(footprint.bounds), when,
                       {"proj:epsg": 32619, "s2:processing_baseline": "05.00"})
    for band, data, nodata in [("B04", np.full((40, 40), value, "uint16"), 0), ("SCL", np.full((40, 40), scl, "uint8"), 0)]:
        path = raster.write_geotiff(folder / f"{index}{band}.tif", data, Affine(30, 0, 300000, 0, -30, 4700010),
                                    "EPSG:32619", nodata=nodata)
        item.add_asset(band, pystac.Asset(str(path), media_type="image/tiff", roles=["data"], extra_fields={
            "proj:shape": [40, 40], "proj:transform": [30, 0, 300000, 0, -30, 4700010],
            "raster:bands": [{"nodata": nodata}]}))
    return item


def test_annual_composites_mask_clouds(tmp_path):
    area = gpd.GeoSeries([box(300100, 4699100, 300900, 4699900)], crs=32619).to_crs(4326).iloc[0]
    values = [(2000, 4), (3000, 5), (9000, 9)]
    items = [scene(tmp_path, i, datetime.datetime(2023, 6 + i, 1), v, s) for i, (v, s) in enumerate(values)]
    out = series.annual_composites(items, SENTINEL2, area, ["red"], 30, 32619)
    red = out[2023]["red"].values
    assert np.nanmax(red) == pytest.approx(0.15) and np.nanmin(red) == pytest.approx(0.15)
    assert out[2023].attrs["n_scenes"] == 3
    assert series.annual_composites([], SENTINEL2, area, ["red"], 30, 32619) == {}
