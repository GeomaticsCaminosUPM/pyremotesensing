"""Cloud, shadow and defective pixel masks. True means usable."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: SCL classes: no data, defective, cloud shadow, cloud medium, cloud high, cirrus.
SCL_INVALID: tuple[int, ...] = (0, 1, 3, 8, 9, 10)
#: The same plus snow or ice.
SCL_INVALID_AND_SNOW: tuple[int, ...] = (*SCL_INVALID, 11)
#: QA_PIXEL bits: fill, dilated cloud, cirrus, cloud, cloud shadow, snow.
QA_PIXEL_BAD_BITS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)


def scl_valid_mask(scl: np.ndarray, invalid: Sequence[int] = SCL_INVALID) -> np.ndarray:
    """Usable pixels of a Sentinel-2 scene classification (SCL) band.

    Args:
        scl: SCL values.
        invalid: Classes to discard.

    Returns:
        Boolean mask.
    """
    return ~np.isin(scl, np.asarray(invalid, dtype=scl.dtype))


def qa_pixel_valid_mask(qa: np.ndarray, bad_bits: Sequence[int] = QA_PIXEL_BAD_BITS) -> np.ndarray:
    """Usable pixels of a Landsat Collection 2 ``QA_PIXEL`` band.

    Args:
        qa: QA_PIXEL values.
        bad_bits: Bit positions that discard a pixel.

    Returns:
        Boolean mask.
    """
    bits = 0
    for bit in bad_bits:
        bits |= 1 << bit
    return (qa.astype(np.uint16) & np.uint16(bits)) == 0


def combine_masks(*masks: np.ndarray) -> np.ndarray:
    """Logical AND of validity masks.

    Args:
        *masks: Boolean arrays of one shape.

    Returns:
        The conjunction.

    Raises:
        ValueError: No mask is given.
    """
    if not masks:
        raise ValueError("at least one mask is required")
    result = np.ones_like(masks[0], dtype=bool)
    for mask in masks:
        result &= mask.astype(bool)
    return result
