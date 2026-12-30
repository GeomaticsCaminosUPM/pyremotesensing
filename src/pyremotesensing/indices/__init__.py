"""Spectral indices.

Modules:
    table: formulas with their bands and reference.
    compute: indices from a set of bands.
"""

from .compute import compute_index, compute_indices, normalized_difference, safe_divide
from .table import INDICES, SpectralIndex

__all__ = [
    "INDICES",
    "SpectralIndex",
    "compute_index",
    "compute_indices",
    "normalized_difference",
    "safe_divide",
]
