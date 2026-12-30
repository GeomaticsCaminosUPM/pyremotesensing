# Grids and files

A `Grid` holds the CRS, the transform and the size of a raster.

```python
import numpy as np

from pyremotesensing import raster, resample

coarse = raster.grid_from_bounds((300000, 4690000, 300400, 4690400), "EPSG:32619", 20)
fine = raster.grid_from_bounds(coarse.bounds, "EPSG:32619", 5)
image = np.random.default_rng(0).uniform(0, 1, (3, *coarse.shape)).astype("float32")

on_fine = resample.reproject_stack(image, coarse, fine)
print(resample.check_alignment(coarse, fine).messages)

raster.write_geotiff("image.tif", on_fine, fine.transform, fine.crs, band_names=["a", "b", "c"])
array, grid, nodata = raster.read_stack("image.tif")
print(array.shape, raster.read_band_names("image.tif"), raster.valid_mask(array, nodata).mean())
```

| Function | What |
|---|---|
| `raster.grid_from_bounds` | snapped grid with an optional margin |
| `raster.utm_epsg` | UTM zone of a geometry |
| `raster.read_rgb` | RGB bands of an orthophoto, whole or a window |
| `raster.single_band` | red, green, blue or luminance |
| `resample.reproject_array`, `reproject_mask` | one band, or a mask with nearest neighbour |
| `resample.default_grid_for` | grid in another CRS |
| `resample.check_alignment` | offset and overlap of two grids |
