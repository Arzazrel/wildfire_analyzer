"""
Geometry utilities.

The KEY design decision here is the "common destination grid". Sentinel-2 and
WorldCover are stored in different CRSs (UTM vs WGS84) on different native
pixel grids. If each layer is cropped independently and squeezed into a
crop_size x crop_size array, pixel (i, j) of one layer does NOT correspond to
the same ground point in the other. Their product (the semantic correction
W * (1 + L)) would then mix risk from one location with land cover from
another -> silent, systematic misinterpretation.

To prevent this we:
    1. Build a square-on-the-ground bbox (correct longitude scaling).
    2. Define ONE destination grid (target CRS = local UTM, a fixed affine
       transform, fixed width/height = crop_size).
    3. Reproject EVERY raster (all Sentinel bands AND WorldCover) onto that
       exact same grid.

After this, pixel (i, j) is guaranteed to be the same ground point in all
layers, regardless of their native CRS or resolution.
"""

import math

from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.crs import CRS


def create_bbox(lat, lon, size_km):
    """
    Square-on-the-ground bounding box centered on (lat, lon).

    A degree of longitude shrinks with latitude (cos(lat)); using the same
    degree delta for lat and lon would make the box a rectangle on the
    ground and stretch the rendered image. We scale the longitude delta by
    1 / cos(lat) so the box is (approximately) square in meters.

    Returns:
        list [west, south, east, north] in WGS84 degrees.
    """
    half = size_km / 2.0
    dlat = half / 111.0
    # Guard against cos -> 0 near the poles.
    coslat = max(math.cos(math.radians(lat)), 1e-6)
    dlon = half / (111.0 * coslat)

    return [lon - dlon, lat - dlat, lon + dlon, lat + dlat]


def utm_crs_for(lat, lon):
    """
    Pick the local UTM zone CRS for (lat, lon).

    UTM is metric and locally conformal, so a square-on-ground AOI maps to a
    near-square pixel grid with minimal distortion — ideal as the common
    target CRS.
    """
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    # EPSG 326xx = WGS84 / UTM north; 327xx = south.
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)


def build_destination_grid(bbox, lat, lon, crop_size):
    """
    Build the common destination grid shared by every layer.

    Args:
        bbox : [west, south, east, north] in WGS84.
        lat, lon : AOI center (used to pick the UTM zone).
        crop_size : int, output pixels per side.

    Returns:
        dst_crs : rasterio CRS (local UTM)
        dst_transform : affine transform of the destination grid
        width, height : int (both = crop_size)
        dst_bounds : (west, south, east, north) in dst_crs meters
    """
    from rasterio.warp import transform_bounds

    dst_crs = utm_crs_for(lat, lon)
    west, south, east, north = bbox

    # Project the WGS84 bbox corners into the target UTM CRS.
    w2, s2, e2, n2 = transform_bounds("EPSG:4326", dst_crs,
                                      west, south, east, north)

    dst_transform = transform_from_bounds(
        w2, s2, e2, n2, crop_size, crop_size
    )
    return dst_crs, dst_transform, crop_size, crop_size, (w2, s2, e2, n2)
