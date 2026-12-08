import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.append(
    str(ROOT)
)

from src.downloader import (
    load_required_bands
)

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

for k, v in bands.items():

    if k == "scene_id":
        continue

    print(
        k,
        v.shape,
        v.min(),
        v.max()
    )