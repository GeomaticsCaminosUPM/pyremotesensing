# Sharpening

Put the multispectral image on the grid of the high resolution band, then sharpen.

```python
import numpy as np

from pyremotesensing import raster, resample, sharpening

rng = np.random.default_rng(0)
coarse = raster.grid_from_bounds((300000, 4690000, 300200, 4690200), "EPSG:32619", 10)
fine = raster.grid_from_bounds(coarse.bounds, "EPSG:32619", 4)
image = rng.uniform(0.05, 0.4, (4, *coarse.shape)).astype("float32")
detail = rng.uniform(0, 255, fine.shape).astype("float32")

on_fine = resample.reproject_stack(image, coarse, fine)
mask = np.all(np.isfinite(on_fine), axis=0)
result = sharpening.gram_schmidt_sharpening(on_fine, detail, mask)
print(sharpening.sharpening_quality(image, result.fused, fine, coarse))
```

For an orthophoto take `raster.read_rgb` and `raster.single_band`.
