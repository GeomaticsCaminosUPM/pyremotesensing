# Catalogues and imagery

## Search scenes

```python
from shapely.geometry import box

from pyremotesensing import catalog

area = box(-71.108, 42.357, -71.092, 42.367)
client = catalog.open_catalog()
scenes = catalog.search_items(client, "sentinel-2-l2a", area, catalog.seasonal_ranges(2023, 2023, (6, 8)), 20)
best = catalog.best_per_tile(scenes)
print(len(scenes), [s.id for s in best])
```

## Mosaic

```python
from pyremotesensing import imagery

mosaic = imagery.download_mosaic(
    area.bounds, "2023-06-01/2023-08-31", ["red", "nir", "swir1"], require_coverage=True
)
print(mosaic.array.shape, mosaic.grid.resolution, mosaic.coverage)
```

| Argument | Meaning | Default |
|---|---|---|
| `sensor` | `imagery.SENTINEL2` or `imagery.LANDSAT` | Sentinel-2 |
| `max_cloud_cover` | largest scene cloud cover in percent | 20 |
| `scenes_per_tile` | more scenes close gaps | 1 |
| `max_scenes` | upper number of scenes | none |
| `require_coverage` | raise when the area is not covered | warn |

The values are surface reflectance. The grid has the finest pixel size of the requested bands.

## Band names

| Name | Sentinel-2 | Landsat |
|---|---|---|
| `blue` | B02 | blue |
| `green` | B03 | green |
| `red` | B04 | red |
| `nir` | B8A | nir08 |
| `nir_broad` | B08 | |
| `swir1` | B11 | swir16 |
| `swir2` | B12 | swir22 |

## Web map tiles

The default source is Esri World Imagery. Another source is a URL with `{x}`, `{y}`, `{z}` or `{quadkey}`.
Check the terms of use of the provider.

```python
imagery.download_tiles((-71.100, 42.361, -71.098, 42.362), 18, "ortho.tif", cache_dir="tile_cache")
```

## Products on disk

`imagery.discover_bands` reads a `.SAFE` folder, a folder with one file per band or a multiband GeoTIFF.

```python
from pyremotesensing import raster

raster.write_geotiff("product.tif", mosaic.array, mosaic.grid.transform, mosaic.grid.crs, band_names=["B04", "B8A", "B11"])
found = imagery.discover_bands("product.tif")
array, grid, nodata = imagery.read_band(imagery.select_bands(found, ["B8A"])[0])
reflectance = imagery.to_reflectance(array)
```
