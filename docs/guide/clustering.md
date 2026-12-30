# Clustering

```python
import numpy as np

from pyremotesensing import clustering

rng = np.random.default_rng(0)
image = rng.normal(0, 0.02, (2, 60, 60))
image[0, :20] += 0.5
image[1, 20:40] += 0.5

result = clustering.fit_kmeans(image, band_names=["red", "nir"],
                               settings=clustering.KMeansSettings(candidates=(2, 3, 4)))
print(result.n_clusters, result.diagnostics[["n_clusters", "silhouette_score"]])
print(clustering.cluster_spectra(image, result.labels, ["red", "nir"]))
```

## Named classes

The caller gives the class names. Reference samples decide which cluster is which.

```python
classes = ["soil", "vegetation", "other"]
sample_clusters = [result.labels[0, 0], result.labels[30, 0], result.labels[50, 0]]
table = clustering.contingency_table(sample_clusters, classes, result.n_clusters, classes)
mapping, ambiguous = clustering.assign_classes(table)
clustering.validate_mapping(mapping, result.n_clusters, classes)
print(mapping, clustering.remap(result.labels, mapping, classes).max())
```

## Same numbers in two runs

```python
again = clustering.fit_kmeans(image, settings=clustering.KMeansSettings(n_clusters=3, seed=1))
order = clustering.align_clusters(result.centroids.to_numpy(), again.centroids.to_numpy())
renumbered = clustering.remap(again.labels, order)
```

K-means with several threads can differ in the last digits between runs.
Set `OMP_NUM_THREADS=1` for identical numbers.
