# test_band_download.py

from src.downloader import (
    search_latest_scene,
    download_band
)

bbox = [
    11.5,
    42.8,
    11.7,
    43.0
]

scene = search_latest_scene(
    bbox
)

href = scene["assets"]["B04"]["href"]

band = download_band(
    href
)

print(
    "Shape:",
    band.shape
)

print(
    "Min:",
    band.min()
)

print(
    "Max:",
    band.max()
)
