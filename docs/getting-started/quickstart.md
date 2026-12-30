# Quickstart

A summer mosaic of a part of Cambridge, Massachusetts, and its vegetation index.

```python
import numpy as np

from pyremotesensing import imagery, indices

bbox = (-71.108, 42.357, -71.092, 42.367)  # west, south, east, north
mosaic = imagery.download_mosaic(bbox, "2023-06-01/2023-09-30", ["red", "nir_broad"])
bands = dict(zip(mosaic.bands, mosaic.array))
ndvi = indices.compute_index("ndvi", {"nir": bands["nir_broad"], "red": bands["red"]})
print(mosaic.coverage, float(np.nanmedian(ndvi)))
```

The [example notebook](../examples/cambridge.ipynb) goes on with composites and clusters.
