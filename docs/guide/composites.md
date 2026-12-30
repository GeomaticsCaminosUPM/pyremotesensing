# Clouds and composites

## Masks

True means usable.

```python
import numpy as np

from pyremotesensing import clouds, composites

scl = np.array([[4, 9], [5, 11]])
qa = np.array([[64, 8], [64, 64]], dtype="uint16")
print(clouds.scl_valid_mask(scl))
print(clouds.scl_valid_mask(scl, clouds.SCL_INVALID_AND_SNOW))
print(clouds.qa_pixel_valid_mask(qa))
```

## Composite of arrays

```python
stack = np.random.default_rng(0).uniform(0, 1, (6, 10, 10))
years = np.array([2022, 2022, 2022, 2023, 2023, 2023])
median = composites.composite(stack)
low = composites.composites_by_period(stack, years, percentile=25, minimum_observations=2)
print(median.shape, list(low))
```

## Yearly composites from a catalogue

Needs the extra `series`.

```python
from shapely.geometry import box

from pyremotesensing import catalog, imagery, raster
from pyremotesensing.imagery import series

area = box(-71.108, 42.357, -71.092, 42.367)
sensor = imagery.LANDSAT
items = catalog.search_items(
    catalog.open_catalog(), sensor.collection, area, catalog.seasonal_ranges(2022, 2023, (7, 8)), 30,
    excluded_platforms=sensor.excluded_platforms,
)
by_year = series.annual_composites(items, sensor, area, ["red", "nir"], 30, raster.utm_epsg(area))
print({year: image.attrs["n_scenes"] for year, image in by_year.items()})
```
