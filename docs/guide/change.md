# Change detection

Start with one set of index images per year.

```python
import geopandas as gpd
import numpy as np
from shapely.geometry import box

from pyremotesensing import change, raster

rng = np.random.default_rng(0)
grid = raster.grid_from_bounds((300000, 4690000, 300600, 4690600), "EPSG:32619", 30)
by_year = {y: {n: rng.normal(0, 0.01, grid.shape) for n in ["ndbi", "ui"]} for y in range(2018, 2024)}
for year in range(2021, 2024):
    for image in by_year[year].values():
        image[:5, :5] += 0.5

polygons = gpd.GeoDataFrame(geometry=[box(300000, 4690450, 300150, 4690600)], crs=grid.crs)
years, scores, fractions, flags = [], [], [], {}
for interval in change.annual_differences(by_year):
    score = change.change_score(interval)
    table = change.change_per_polygon(polygons, score, grid)
    years.append(interval.year_end)
    scores.append(table.percentile_95_change_score.iloc[0])
    fractions.append(table.changed_pixel_fraction.iloc[0])
    flags[interval.year_end] = score["change_flag"]

print(change.select_change_year(years, scores, fractions))
print(change.last_change_year(flags).max())
```

The result says when a change happened, not what it was.
The score is relative to the rest of the image in each interval.
The year of change is the break with the highest smoothed score, so check `interval_start` and `interval_end`.
