from src.search import search_latest_scene
from src.downloader import load_required_bands
from src.indices import (
    compute_ndvi,
    compute_ndmi
)

bbox = [
    11.57,
    42.84,
    11.67,
    42.94
]

item = search_latest_scene(bbox)

bands = load_required_bands(
    item,
    crop_size=512
)

blue = bands["B02"] / 10000.0
red = bands["B04"] / 10000.0
nir = bands["B08"] / 10000.0
swir = bands["B11"] / 10000.0

ndvi = compute_ndvi(
    nir,
    red
)

ndmi = compute_ndmi(
    nir,
    swir
)

print(
    "NDVI",
    ndvi.min(),
    ndvi.max(),
    ndvi.mean()
)

print(
    "NDMI",
    ndmi.min(),
    ndmi.max(),
    ndmi.mean()
)
