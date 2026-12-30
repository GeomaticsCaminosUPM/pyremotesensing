import datetime

import numpy as np
import pystac
import pytest
from rasterio.transform import Affine
from shapely.geometry import box, mapping

from pyremotesensing import catalog, imagery, raster
from pyremotesensing.imagery import mosaic as mosaic_module
from pyremotesensing.imagery import tiles

UTM = "EPSG:32619"


def test_reflectance():
    assert imagery.sentinel2_boa_offset("05.10") == -1000
    assert imagery.sentinel2_boa_offset("02.14") == 0
    assert imagery.sentinel2_boa_offset(None, datetime.date(2023, 1, 1)) == -1000
    out = imagery.sentinel2_reflectance(np.array([0, 3000]), -1000)
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.2)
    out = imagery.landsat_reflectance(np.array([0, 10000]))
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.075)


def scene(folder, name, x0, value, cloud, tile):
    path = raster.write_geotiff(
        folder / f"{name}.tif", np.full((10, 10), value, "uint16"), Affine(10, 0, x0, 0, -10, 4700100), UTM, nodata=0
    )
    item = pystac.Item(
        name, mapping(box(0, 0, 1, 1)), [0, 0, 1, 1], datetime.datetime(2023, 6, 1),
        {"s2:processing_baseline": "05.00", "eo:cloud_cover": cloud, "s2:mgrs_tile": tile},
    )
    item.add_asset("B04", pystac.Asset(str(path)))
    return item


def test_mosaic_uses_every_tile(tmp_path):
    items = [scene(tmp_path, "a", 300000, 3000, 1, "A"), scene(tmp_path, "b", 300100, 5000, 2, "B")]
    grid = raster.grid_from_bounds((300000, 4700000, 300200, 4700100), UTM, 10)
    out = imagery.mosaic_items(items, ["red"], grid)
    assert out.coverage["red"] == 1
    assert out.array[0, 0, 0] == pytest.approx(0.2) and out.array[0, 0, -1] == pytest.approx(0.4)
    assert mosaic_module.mosaic_items(items[:1], ["red"], grid).coverage["red"] == 0.5
    with pytest.raises(ValueError):
        imagery.mosaic_items(items, ["nir"], grid)


def test_best_per_tile_and_seasons(tmp_path):
    items = [scene(tmp_path, n, 0, 1, c, t) for n, c, t in [("a", 9, "A"), ("b", 3, "A"), ("c", 5, "B")]]
    assert [i.id for i in catalog.best_per_tile(items)] == ["b", "c"]
    assert [i.id for i in catalog.best_per_tile(items, 2)] == ["b", "c", "a"]
    assert catalog.seasonal_ranges(2020, 2020, (1, 2)) == ["2020-01-01/2020-02-29"]
    assert catalog.seasonal_ranges(2020, 2020, (11, 2)) == ["2020-11-01/2021-02-28"]


def test_local_bands(tmp_path):
    transform = Affine(10, 0, 0, 0, -10, 0)
    for name in ("B04", "B8A"):
        raster.write_geotiff(tmp_path / f"T_{name}.tif", np.ones((2, 2), "uint16"), transform, UTM)
    found = imagery.discover_bands(tmp_path)
    assert [b.name for b in imagery.select_bands(found, ["b8a", "b04"])] == ["B8A", "B04"]
    with pytest.raises(ValueError):
        imagery.select_bands(found, ["B02"])
    with pytest.raises(ValueError):
        imagery.select_bands(found, ["B04"], excluded=["B04"])


def test_to_reflectance():
    assert imagery.to_reflectance(np.array([2000.0]))[0] == pytest.approx(0.2)
    assert imagery.to_reflectance(np.array([0.3]))[0] == pytest.approx(0.3)


class Answer:
    def __init__(self, status, content=b""):
        self.status_code, self.content, self.ok = status, content, status == 200


def png():
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (256, 256), (10, 20, 30)).save(buffer, "PNG")
    return buffer.getvalue()


def test_tiles(tmp_path, monkeypatch):
    bbox = (-71.101, 42.360, -71.100, 42.361)
    monkeypatch.setattr(tiles.requests.Session, "get", lambda *a, **k: Answer(200, png()))
    path = imagery.download_tiles(bbox, 16, tmp_path / "o.tif", pause_s=0, cache_dir=tmp_path / "c")
    array, grid, _ = raster.read_stack(path)
    assert array[:, 0, 0].tolist() == [10, 20, 30] and grid.crs.to_epsg() == 3857
    monkeypatch.setattr(tiles.requests.Session, "get", lambda *a, **k: Answer(404))
    with pytest.raises(RuntimeError):
        imagery.download_tiles(bbox, 16, tmp_path / "p.tif", pause_s=0)
    monkeypatch.setattr(tiles.requests.Session, "get", lambda *a, **k: Answer(403))
    with pytest.raises(RuntimeError, match="refused"):
        imagery.download_tiles(bbox, 16, tmp_path / "p.tif", pause_s=0)


def test_zoom():
    assert tiles.zoom_for_resolution(1.0, 0) == 17
    assert tiles.zoom_within_budget((-71.2, 42.3, -71.0, 42.4), 18, 4) < 18
