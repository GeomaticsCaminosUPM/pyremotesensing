# How it works

References are in [References](references.md).

## Reflectance

| Data | Formula |
|---|---|
| Sentinel-2 L2A | \( \rho = (DN + o) / 10000 \), with \( o = -1000 \) from processing baseline 04.00, else 0 |
| Landsat Collection 2 Level-2 | \( \rho = 0.0000275 \, DN - 0.2 \) |

\( DN \) is the stored number and \( \rho \) the surface reflectance. \( DN = 0 \) means no data.

## Composites

For each pixel, over the \( n \) valid values of a period, the composite is the median or a percentile.
Pixels with fewer than the minimum number of observations are empty.

## Indices

A normalised difference of two bands \( a \) and \( b \) is \( (a - b) / (a + b) \).

| Index | Formula | Source |
|---|---|---|
| NDVI | \( (N - R)/(N + R) \) | Rouse et al. |
| MNDWI | \( (G - S_1)/(G + S_1) \) | Xu 2006 |
| NDBI | \( (S_1 - N)/(S_1 + N) \) | Zha et al. |
| UI | \( (S_2 - N)/(S_2 + N) \) | Kawamura et al. |
| VrNIR-BI | \( (R - N)/(R + N) \) | Estoque and Murayama |
| VgNIR-BI | \( (G - N)/(G + N) \) | Estoque and Murayama |
| IBI | \( (A - B)/(A + B) \), \( A = 2S_1/(S_1+N) \), \( B = N/(N+R) + G/(G+S_1) \) | Xu 2008 |
| Clay ratio | \( S_1 / S_2 \) | Sabins |
| Brightness | \( (B + G + R)/3 \) | this package |
| SWIR albedo | \( (S_1 + S_2)/2 \) | this package |
| Spectral flatness | standard deviation over the bands divided by their mean | this package |

\( B, G, R, N, S_1, S_2 \) are the blue, green, red, near infrared and the two shortwave infrared bands.

## Gram-Schmidt sharpening

With multispectral bands \( M_1 \dots M_n \) on the fine grid as vectors of pixels:

1. The synthetic panchromatic band is \( P = \frac{1}{n} \sum_i M_i \).
2. The high resolution band is histogram matched to \( P \), giving \( H \).
3. Gram-Schmidt on \( v_0 = P, v_i = M_i \) gives \( u_i = v_i - \sum_{j<i} c_{ij} u_j \), with
   \( c_{ij} = \langle v_i, u_j \rangle / \langle u_j, u_j \rangle \).
4. \( u_0 \) is replaced by \( H \).
5. The inverse is \( \hat M_i = u_i + \sum_{j<i} c_{ij} u_j \).

The spectral angle between two spectra \( a, b \) is \( \arccos \frac{a \cdot b}{|a|\,|b|} \).

## K-means and silhouette

K-means finds \( k \) centroids \( \mu_c \) that minimise the inertia \( \sum_x \min_c \lVert x - \mu_c \rVert^2 \).
Mini-batch K-means updates them with small random samples.
Bands are scaled to mean 0 and variance 1 by default.

For a pixel, \( a \) is the mean distance to its own cluster and \( b \) the smallest mean distance to another one.
Its silhouette is \( s = (b - a) / \max(a, b) \).
The number of clusters with the highest mean \( s \) is chosen.

Classes and runs are matched by the Hungarian method, which maximises the total agreement one to one.

## Change score

For an index, \( d \) is the absolute difference between two years.

\[ z = \frac{d - \operatorname{median}(d)}{1.4826 \, \operatorname{MAD}(d)} \]

MAD is the median of \( |d - \operatorname{median}(d)| \).

| Value | Meaning | Default |
|---|---|---|
| combined score | mean of \( z \) over the indices | |
| supporting index | \( z \) above its own 99th percentile | |
| change flag | enough supporting indices, or one \( z \) above a limit | 2 indices, limit 6 |

The year of change is the interval with the highest score, smoothed over 3 intervals, among those
where at least 10 % of the pixels changed and the change persists.
The confidence \( m / (m + 3) \), with \( m \) the smoothed score, is a heuristic and not a probability.
