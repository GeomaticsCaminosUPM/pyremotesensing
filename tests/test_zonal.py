import geopandas as gpd
import numpy as np
from shapely.geometry import box

from pyremotesensing import zonal


def polygons():
    return gpd.GeoDataFrame(
        {"id": [5, 7]}, geometry=[box(300000, 4700020, 300020, 4700040), box(300020, 4700000, 300040, 4700020)],
        crs=32619,
    )


def test_ids_and_statistics(grid):
    ids = zonal.rasterize_ids(polygons(), grid, "id")
    assert (ids == 5).sum() == 4 and (ids == -1).sum() == 8
    values = np.arange(16, dtype=float).reshape(4, 4)
    values[0, 0] = np.nan
    out = zonal.zonal_statistics(ids, values, [5, 7, 9], ("count", "median"))
    assert out["count"].tolist() == [3, 4, 0]
    assert out["median"].iloc[0] == 4 and np.isnan(out["median"].iloc[2])


def test_majority_ties_go_to_the_lowest_class():
    ids = np.array([[1, 1, 1, 1, 2]])
    classes = np.array([[3, 1, 1, 3, -1]])
    out = zonal.zonal_majority(ids, classes, [1, 2])
    assert out.loc[1, "majority"] == 1 and out.loc[1, "second"] == 3
    assert out.loc[1, "majority_share"] == 0.5
    assert out.loc[2].isna()["majority"] and out.loc[2, "nodata_fraction"] == 1


def test_sample_at_polygons(grid):
    values = np.arange(16, dtype=float).reshape(4, 4)
    out = zonal.sample_at_polygons(polygons(), values, grid)
    assert out["value"].tolist() == [5, 15]
    assert set(out["sampling_method"]) == {"centroid"}
