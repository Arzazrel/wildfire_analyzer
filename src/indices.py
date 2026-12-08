"""
Spectral indices for wildfire pre-analysis.

All Sentinel-2 L2A bands are converted from Digital Numbers (DN) to physical
surface reflectance BEFORE any index is computed.

Radiometric correction:
Sentinel-2 L2A products with Processing Baseline >= 04.00 (acquisitions from
2022-01-25 onward) store reflectance with an additive offset:
    reflectance = (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE
                = (DN - 1000) / 10000        (typical values)

NaN handling:
Cloud-masked pixels arrive as NaN. NaN propagates naturally through the
arithmetic here, so masked pixels stay NaN in every index and are excluded
later from the risk ranking. We deliberately do NOT clip NaN away.
"""

import numpy as np
# project imports
from src.constants import (
    S2_QUANTIFICATION_VALUE,
    S2_BOA_ADD_OFFSET,
    EPS,
)


def to_reflectance(arr, add_offset=None, quantification=None):
    """
    Convert Sentinel-2 DN to physical reflectance.

    Args:
        arr : np.ndarray
              Raw band as float (DN). May contain NaN (already cloud-masked).
        add_offset : float, optional
                     BOA_ADD_OFFSET from the scene STAC metadata. Falls back 
                     to the baseline >= 04.00 default (-1000) when None.
        quantification : float, optional BOA_QUANTIFICATION_VALUE from 
                         STAC metadata. Falls back to 10000.

    Returns:
        np.ndarray Reflectance, nominally in [0, 1]. NaN is preserved.
    """
    
    if add_offset is None:
        add_offset = S2_BOA_ADD_OFFSET
    if quantification is None:
        quantification = S2_QUANTIFICATION_VALUE

    # (DN + offset) / quantification. NaN stays NaN.
    return (arr + add_offset) / quantification


def compute_ndvi(red, nir, add_offset=None, quantification=None):
    """
    NDVI = (NIR - Red) / (NIR + Red).  Range [-1, 1].

    Greenness / standing biomass proxy. High NDVI => more potential fuel.
    
    Args:
        Bands: Red = B04, NIR = B08.
        
    Returns: NDVI
    """
    red = to_reflectance(red, add_offset, quantification)
    nir = to_reflectance(nir, add_offset, quantification)

    ndvi = (nir - red) / (nir + red + EPS)
    return np.clip(ndvi, -1.0, 1.0)


def compute_ndmi(nir, swir, add_offset=None, quantification=None):
    """
    NDMI = (NIR - SWIR1) / (NIR + SWIR1).  Range [-1, 1].

    Vegetation water content. High NDMI => moist vegetation (hard to ignite);
    low NDMI => dry vegetation. Bands: NIR = B08, SWIR1 = B11.
    
    Returns: NDMI
    """
    nir = to_reflectance(nir, add_offset, quantification)
    swir = to_reflectance(swir, add_offset, quantification)

    ndmi = (nir - swir) / (nir + swir + EPS)
    return np.clip(ndmi, -1.0, 1.0)


def compute_evi(blue, red, nir, add_offset=None, quantification=None):
    """
    EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1).  Range ~[-1, 1].

    Enhanced Vegetation Index: like NDVI but saturates less over dense
    canopies and is more robust to atmospheric/soil effects. Combined with
    NDVI in the fuel term to better separate high-biomass forests.
    Bands: Blue = B02, Red = B04, NIR = B08.
    """
    blue = to_reflectance(blue, add_offset, quantification)
    red = to_reflectance(red, add_offset, quantification)
    nir = to_reflectance(nir, add_offset, quantification)

    evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0 + EPS)
    return np.clip(evi, -1.0, 1.0)
