"""
WorldCover semantic support.

Converts ESA WorldCover class labels into the continuous risk multiplier L
used by wildfire.advanced_wildfire_risk.

The weights live in ONE place only: constants.WORLDCOVER_LABELS. This module
just consumes that table, so the UI legend, the documentation and the actual
computation can never drift apart again.
"""

import numpy as np
# project import
from src.constants import WORLDCOVER_LABELS

# Derive a plain {class_id: L} table from the single source of truth.
WORLDCOVER_WEIGHTS = {
    cls: weight for cls, (_name, weight) in WORLDCOVER_LABELS.items()
}


def convert_labels_to_multiplier(labels):
    """
    Convert a WorldCover label raster into the multiplier raster L.
    Label related Multiplier are taken from project costants.py files

    Args:
        labels : np.ndarray (uint8) WorldCover class ids (10, 20, ... 100).

    Returns:
        np.ndarray (float32) in [-1, 1] L per pixel. 
        Unknown / unmapped class ids default to 0.0 
        (neutral: no semantic correction), which is safe and explicit.
    """
    result = np.zeros_like(labels, dtype=np.float32)

    for cls, weight in WORLDCOVER_WEIGHTS.items():
        result[labels == cls] = weight

    return result
