"""
Validity masking for Sentinel-2 bands.

Two distinct sources of INVALID pixels must be removed before computing
indices and the risk metric:

1. Clouds / shadows / snow  -> detected from the Scene Classification Layer
   (SCL). This is OPTIONAL (toggled by the user).

2. Reprojection nodata      -> after reprojecting each band onto the common
   UTM grid, the corners/edges of the square grid can fall outside the source
   tile. Those pixels are NaN (for continuous bands) or 0 in the SCL. This is
   NOT optional: uncovered pixels carry no data and must always be excluded,
   otherwise they show up as black rectangles in the RGB and as spurious
   near-zero values in the indices.

SCL classes (reference):
0 No data | 1 Saturated/defective | 2 Dark area | 3 Cloud shadow
4 Vegetation | 5 Bare soil | 6 Water | 7 Unclassified
8 Cloud medium | 9 Cloud high | 10 Thin cirrus | 11 Snow/Ice
"""

import numpy as np

# Cloud-related SCL classes to exclude (only when cloud masking is enabled).
CLOUD_CLASSES = [
    1,   # saturated / defective
    3,   # cloud shadow
    8,   # cloud medium probability
    9,   # cloud high probability
    10,  # thin cirrus
    11,  # snow / ice
]

# SCL value used as nodata after reprojection of the (categorical) SCL band.
SCL_NODATA = 0


def build_cloud_mask(scl):
    """
    Boolean mask of pixels valid w.r.t. clouds AND SCL coverage.
    A pixel is False (invalid) if its SCL class is nodata (0) or a
    cloud/shadow/snow class. True means "cloud-clear and covered".

    Args:
        scl : np.ndarray  Scene Classification Layer on the common grid.

    Returns:
        np.ndarray (bool)  True = valid, False = invalid.
    """
    mask = scl != SCL_NODATA          # exclude reprojection nodata in SCL
    for cls in CLOUD_CLASSES:
        mask &= (scl != cls)
    return mask


def coverage_mask(*bands):
    """
    Boolean mask of pixels actually covered by the source scene.
    A pixel is invalid (False) wherever ANY continuous band is NaN, which is
    exactly the reprojection-nodata fill for uncovered grid areas. Applied
    ALWAYS, independently of cloud masking.

    Args:
        *bands : one or more continuous band arrays (with NaN nodata).

    Returns:
        np.ndarray (bool)  True = covered, False = nodata.
    """
    mask = np.ones(bands[0].shape, dtype=bool)
    for b in bands:
        mask &= ~np.isnan(b)
    return mask


def apply_mask(array, mask, fill_value=np.nan):
    """
    Apply a validity mask: pixels where mask is False become `fill_value`
    (NaN by default). NaN already present is preserved.
    """
    result = array.astype(np.float32).copy()
    result[~mask] = fill_value
    return result
