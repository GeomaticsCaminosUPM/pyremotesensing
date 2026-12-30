# Spectral indices

Bands are given by common names.

```python
import numpy as np

from pyremotesensing import indices

bands = {name: np.random.default_rng(i).uniform(0.05, 0.5, (5, 5))
         for i, name in enumerate(["blue", "green", "red", "nir", "swir1", "swir2"])}
out = indices.compute_indices(bands, ["ndvi", "mndwi", "ndbi"], clip=True)
for name, index in indices.INDICES.items():
    print(name, index.formula, index.reference)
```

| Argument | Effect |
|---|---|
| `clip` | clip to [-1, 1] |
| `positive_only` | differences are NaN where the sum of the bands is not positive |
| `minimum_reflectance` | ratios are NaN where a band is darker |

A zero denominator gives NaN. The formulas are in [How it works](../theory/index.md).
