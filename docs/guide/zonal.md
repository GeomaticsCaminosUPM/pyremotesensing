# Statistics per polygon

```python
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from pyremotesensing import raster, zonal

grid = raster.grid_from_bounds((300000, 4690000, 300100, 4690100), "EPSG:32619", 10)
polygons = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[box(300000, 4690000, 300050, 4690050),
                            box(300050, 4690050, 300100, 4690100)], crs=grid.crs)
values = np.random.default_rng(0).uniform(0, 1, grid.shape)
classes = (values > 0.5).astype(int)

ids = zonal.rasterize_ids(polygons, grid, "id")
print(zonal.zonal_statistics(ids, values, [1, 2], ("count", "median", "p95")))
print(zonal.zonal_majority(ids, classes, [1, 2], minimum_valid_pixels=3))
print(zonal.sample_at_polygons(polygons, values, grid))
```

Ties of the majority go to the lowest class.
