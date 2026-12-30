"""Remote sensing workflows for any topic.

Modules:
    raster: grids, reading and writing of GeoTIFF files.
    resample: reprojection, stacking and co-registration.
    catalog: STAC catalogues and scene search.
    imagery: Sentinel-2, Landsat and web map tile readers.
    clouds: masks from SCL and QA_PIXEL.
    composites: median and percentile composites.
    indices: spectral indices.
    sharpening: Gram-Schmidt spectral sharpening and its quality.
    clustering: K-means, cluster spectra and cluster assignment.
    change: annual differences, change scores and year of change.
    zonal: statistics per polygon.

The subpackages are imported on demand.
"""

__version__ = "0.1.0"
