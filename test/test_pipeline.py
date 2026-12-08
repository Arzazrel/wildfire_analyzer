import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.append(
    str(ROOT)
)

from src.downloader import (
    load_required_bands
)

from src.indices import *

from src.wildfire import *


bbox = [
    11.55,
    42.85,
    11.69,
    42.95
]

bands = load_required_bands(
    bbox,
    crop_size=512
)

blue = bands["B02"]
red = bands["B04"]
nir = bands["B08"]
swir = bands["B11"]

ndvi = compute_ndvi(
    red,
    nir
)

evi = compute_evi(
    blue,
    red,
    nir
)

ndmi = compute_ndmi(
    nir,
    swir
)

F = fuel_load(
    ndvi,
    evi
)

D = dryness(
    ndmi
)

W = wildfire_risk(
    D,
    F
)

print()
print("NDVI:", ndvi.min(), ndvi.max())
print("EVI :", evi.min(), evi.max())
print("NDMI:", ndmi.min(), ndmi.max())

print()
print("Fuel:", F.min(), F.max())
print("Dry :", D.min(), D.max())
print("Risk:", W.min(), W.max())
