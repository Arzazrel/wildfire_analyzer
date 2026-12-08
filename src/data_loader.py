"""
Sentinel and WorldCover downloader.

This module is responsible for:

- Authentication
- Sentinel-2 download
- WorldCover download
"""

import os
from dotenv import load_dotenv

from sentinelhub import (
    SHConfig,
    SentinelHubRequest,
    DataCollection,
    MimeType,
    CRS,
    BBox
)

load_dotenv()


def get_config():
    """
    Read credentials from .env
    """

    config = SHConfig()

    config.sh_client_id = os.getenv(
        "CLIENT_ID"
    )

    config.sh_client_secret = os.getenv(
        "CLIENT_SECRET"
    )

    return config

def get_bbox(west,south,east,north):
    """
    Convert coordinates into SentinelHub BBox.
    
    Args:
        limiters of the map recangle (BBox)
    
    Returns:
        bbox
    """

    return BBox(
        bbox=(
            west,
            south,
            east,
            north
        ),
        crs=CRS.WGS84
    )

# download sentinel-2
def download_sentinel_rgb(bbox,resolution=50):
    """
    Download an RGB true-color image of an area from Sentinel-2 L2A via the
    Sentinel Hub Process API.

    Used initially for testing (quick visual check of the AOI, before the
    full index/metric pipeline).

    Bands:
        B4 = Red
        B3 = Green
        B2 = Blue

    Args:
        bbox (sentinelhub.BBox): the geographic area to download, as a
            Sentinel Hub BBox object (the rectangle west/south/east/north
            plus its CRS). Defines WHICH ground area is requested.
        resolution (int): nominal ground resolution in metres per pixel.
            NOTE: currently NOT applied — the output size is hard-coded to
            512x512 below, so the effective resolution is instead
            (bbox width / 512). Kept in the signature for future use (e.g.
            to derive `size` from `resolution` via bbox_to_dimensions).

    Returns:
        numpy.ndarray: a single image as an array of shape (512, 512, 3),
            with the three channels in R, G, B order. Dtype/scale depend on
            the L2A reflectance returned by Sentinel Hub (typically float
            reflectance in [0, 1], or scaled values depending on config).
    """

    config = get_config()

    evalscript = """
    //VERSION=3

    function setup() {
        return {
            input: [
                "B02",
                "B03",
                "B04"
            ],
            output: {
                bands: 3
            }
        };
    }

    function evaluatePixel(sample) {
        return [
            sample.B04,
            sample.B03,
            sample.B02
        ];
    }
    """

    request = SentinelHubRequest(

        evalscript=evalscript,

        input_data=[
            SentinelHubRequest.input_data(
                data_collection=(
                    DataCollection
                    .SENTINEL2_L2A
                )
            )
        ],

        responses=[
            SentinelHubRequest.output_response(
                "default",
                MimeType.TIFF
            )
        ],

        bbox=bbox,

        size=(512, 512),

        config=config
    )

    data = request.get_data()

    return data[0]
