"""
ESA WorldCover downloader (Planetary Computer backend).

WorldCover is REPROJECTED onto the SAME destination grid as the Sentinel-2
bands (see utils.build_destination_grid), using NEAREST resampling because
the data is categorical. This guarantees that pixel (i, j) of the label
raster is the exact same ground point as pixel (i, j) of every spectral band,
which is essential for the semantic correction W * (1 + L) to be meaningful.

Graceful degradation: if the service is unreachable or no tile intersects the
AOI, returns None so the caller can run the spectral analysis without the
semantic layer instead of failing.
"""

import requests
import numpy as np
import planetary_computer
import rasterio

from rasterio.io import MemoryFile
from rasterio.warp import reproject, Resampling

SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
_NODATA = 0  # 0 is "no data" in our convention (no valid WorldCover class)


def search_worldcover_scene(bbox):
    """
    Find a WorldCover tile intersecting bbox. 
    The STAC API uses the bbox as a spatial filter: it returns only those 
    WorldCover products that fall (at least partially) within that rectangle. 
    By setting `limit: 1`, you simply get the first tile that covers it.
    
    Args:
        bbox: [west, south, east, north] WGS84.
              a geographic rectangle that encompasses your area of ​​interest, 
              defined by four numbers: the western, southern, eastern, and northern boundaries

    Returns: 
        item or None.
    """
    payload = {"collections": ["esa-worldcover"], "bbox": bbox, "limit": 1}
    r = requests.post(SEARCH_URL, json=payload, timeout=60)
    r.raise_for_status()
    features = r.json().get("features", [])
    return features[0] if features else None


def download_worldcover(grid, bbox):
    """
    Download WorldCover labels and reproject onto the shared grid.

    Args:
        grid : tuple (dst_crs, dst_transform, width, height, dst_bounds) from
               utils.build_destination_grid.
        bbox : [west, south, east, north] WGS84 (STAC search only).
               passed to search_worldcover_scene.

    Returns
        np.ndarray (uint8) aligned to the grid, OR None if unavailable.
    """
    dst_crs, dst_transform, width, height, _ = grid
    try:
        item = search_worldcover_scene(bbox)
        if item is None:
            print("WorldCover: no tile intersects the AOI.")
            return None

        print("WorldCover item:", item["id"])
        signed = planetary_computer.sign(item["assets"]["map"]["href"])

        r = requests.get(signed, timeout=120)
        r.raise_for_status()

        with MemoryFile(r.content) as mem:
            with mem.open() as src:
                dst = np.full((height, width), _NODATA, dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest,  # categorical
                    dst_nodata=_NODATA,
                )

        print("WorldCover classes:", np.unique(dst))
        return dst

    except Exception as e:
        print("WorldCover download failed:", e)
        return None
