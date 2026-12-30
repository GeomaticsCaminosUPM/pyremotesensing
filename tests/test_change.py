import geopandas as gpd
import numpy as np
from shapely.geometry import box

from pyremotesensing import change


def test_differences_skip_missing_years():
    by_year = {2000: {"a": np.array([1.0, 2.0])}, 2003: {"a": np.array([4.0, 1.0])}}
    interval = change.annual_differences(by_year)[0]
    assert interval.interval_years == 3
    assert interval.absolute_differences["a"].tolist() == [3, 1]


def test_robust_standardize():
    out = change.robust_standardize(np.array([1.0, 2.0, 3.0, np.nan]))
    assert out[1] == 0 and np.isclose(out[2], 1 / 1.4826) and np.isnan(out[3])


def test_score_and_polygons(grid):
    rng = np.random.default_rng(0)
    before = {n: rng.normal(0, 0.01, (4, 4)) for n in "ab"}
    after = {n: before[n] + rng.normal(0, 0.001, (4, 4)) for n in "ab"}
    for n in "ab":
        after[n][0, 0] += 1
    interval = change.annual_differences({1: before, 2: after})[0]
    score = change.change_score(interval, reference_percentile=90)
    assert score["change_flag"][0, 0] and score["supporting_index_count"][0, 0] == 2
    polygons = gpd.GeoDataFrame(geometry=[box(300001, 4700031, 300009, 4700039)], crs=32619)
    out = change.change_per_polygon(polygons, score, grid)
    assert out.changed_pixel_fraction.iloc[0] == 1 and out.mixed_pixel_flag.iloc[0]


def test_select_change_year():
    years = [2001, 2002, 2003, 2004, 2005]
    result = change.select_change_year(years, [0.1, 0.2, 5, 6, 5.5], [0.01, 0.02, 0.5, 0.6, 0.55])
    assert result.detected and result.year == 2005 and result.status == "resolved"
    assert 0 < result.confidence < 1
    quiet = change.select_change_year(years, [0.1] * 5, [0.01] * 5)
    assert quiet.detected is False and quiet.year is None


def test_one_interval_and_none():
    one = change.select_change_year([2001], [9.0], [0.5])
    assert one.status == "interval_only" and one.confidence == 0.75
    assert change.select_change_year([], [], []).status == "no_change"


def test_last_change_year():
    out = change.last_change_year({2002: np.array([True, False]), 2001: np.array([True, True])})
    assert out.tolist() == [2002, 2001]
