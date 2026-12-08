from src.worldcover_downloader import (
    download_worldcover
)

bbox = [
    11.55,
    42.84,
    11.69,
    42.94
]

labels = download_worldcover(
    bbox
)

print(labels.shape)

print(
    "Unique labels:"
)

print(sorted(set(
    labels.flatten()
)))
