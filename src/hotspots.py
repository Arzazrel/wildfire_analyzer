"""
Hotspot / coldspot extraction.

Finds the highest-risk locations (hotspots, "best" = highest priority) and
the lowest-risk locations (coldspots, "worst" = areas to avoid) inside the
risk map, with spatial non-maximum suppression so points do not cluster.

NaN safety:
Cloud-masked and hard-excluded pixels carry NaN or the sentinel minimum.
* ignore NaN explicitly (np.nan{arg}max);
* mark every consumed/suppressed pixel with a sentinel so it cannot be selected again;
* stop early when no valid candidate remains.
"""

import numpy as np

# Sentinels placed on already-consumed pixels so they are never re-selected.
_SENTINEL_LOW = -np.inf   # used when searching for maxima (hotspots)
_SENTINEL_HIGH = +np.inf  # used when searching for minima (coldspots)


def _suppress_window(arr, y, x, min_distance, sentinel):
    """
    Blank a square neighborhood around (y, x) with `sentinel`, in place.

    This is the non-maximum suppression step: after a point is selected, the
    pixels around it are set to the sentinel so the next iteration cannot pick
    a near-duplicate right next to it. The window is clipped to the array
    bounds, so points near the edges are handled safely.

    Args:
        arr (np.ndarray): the working risk map, modified in place.
        y, x (int): row/column of the just-selected point.
        min_distance (int): half-side of the square window, in pixels. The
            suppressed region spans roughly 2*min_distance per side, so it also
            sets the minimum spacing between two selected points.
        sentinel (float): value to write (+inf or -inf, per search direction).

    Returns:
        None. `arr` is modified in place.
    """
    
    y0 = max(0, y - min_distance)
    y1 = min(arr.shape[0], y + min_distance)
    x0 = max(0, x - min_distance)
    x1 = min(arr.shape[1], x + min_distance)
    arr[y0:y1, x0:x1] = sentinel


def _extract_extrema(risk_map, n_points, min_distance, find_max):
    """
    Generic top-N / bottom-N extractor with non-maximum suppression.

    Works on a copy of the map, so the caller's array is never modified. It
    repeatedly selects the current extremum, records it, and suppresses its
    neighborhood, until it has `n_points` points or no valid pixel is left.

    Args:
        risk_map (np.ndarray): 2D risk map; NaN marks invalid pixels and is
            excluded from the search.
        n_points (int): maximum number of points to return (fewer if the map
            runs out of valid, well-separated candidates).
        min_distance (int): half-side, in pixels, of the suppression window;
            controls the minimum spacing between returned points.
        find_max (bool): True -> hotspots (largest values);
            False -> coldspots (smallest values).

    Returns:
        list[dict]: points as {"x": int, "y": int, "risk": float}, ordered from
            most to least extreme (best first). May be shorter than `n_points`,
            or empty if the map has no valid pixels.
    """
    
    work = risk_map.astype(np.float64).copy()
    sentinel = _SENTINEL_LOW if find_max else _SENTINEL_HIGH

    # Pixels that are already NaN must be excluded from the search entirely.
    work[np.isnan(work)] = sentinel

    points = []
    for _ in range(n_points):
        # If every pixel is the sentinel, nothing valid is left.
        if np.all(work == sentinel):
            break

        if find_max:
            idx = np.nanargmax(work)
        else:
            idx = np.nanargmin(work)

        y, x = np.unravel_index(idx, work.shape)
        value = work[y, x]

        # Guard against picking a sentinel (can happen if all-equal).
        if value == sentinel:
            break

        points.append({"x": int(x), "y": int(y), "risk": float(value)})
        _suppress_window(work, y, x, min_distance, sentinel)

    return points


def extract_hotspots(risk_map, n_points=10, min_distance=25):
    """
    Top-N highest-risk locations (priority areas to explore first).

    Args:
        risk_map (np.ndarray): 2D risk map (NaN = invalid, ignored).
        n_points (int): maximum number of hotspots to return (default 10).
        min_distance (int): half-side in pixels of the suppression window,
            i.e. minimum spacing between hotspots (default 25).

    Returns:
        list[dict]: hotspots as {"x", "y", "risk"}, highest risk first.
    """
    
    return _extract_extrema(risk_map, n_points, min_distance, find_max=True)


def extract_coldspots(risk_map, n_points=10, min_distance=25):
    """
    Bottom-N lowest-risk locations (areas to avoid).

    Note:
        Hard-excluded pixels (water / urban / snow) sit at the metric floor, so
        by default the coldspots will mostly land on them. If you want the
        lowest *non-excluded* areas instead, set the excluded pixels to NaN in
        the map before calling, so they are skipped.

    Args:
        risk_map (np.ndarray): 2D risk map (NaN = invalid, ignored).
        n_points (int): maximum number of coldspots to return (default 10).
        min_distance (int): half-side in pixels of the suppression window,
            i.e. minimum spacing between coldspots (default 25).

    Returns:
        list[dict]: coldspots as {"x", "y", "risk"}, lowest risk first.
    """
    
    return _extract_extrema(risk_map, n_points, min_distance, find_max=False)


def pixel_to_latlon(x, y, lat, lon, radius_km, image_size):
    """
    Convert a pixel position (x, y) into geographic (latitude, longitude).

    Assumes the AOI is the square bbox built by utils.create_bbox, centered on
    (lat, lon) with half-side `radius_km`, rendered into `image_size` pixels
    per side. Pixel (0, 0) is the top-left corner (north-west): x increases
    eastward (longitude), y increases southward (latitude).

    Args:
        x (int): pixel column (0 = west edge, increasing eastward).
        y (int): pixel row (0 = north edge, increasing southward).
        lat (float): latitude of the AOI center, in degrees.
        lon (float): longitude of the AOI center, in degrees.
        radius_km (float): half-side of the square AOI, in km.
        image_size (int): side of the raster, in pixels (assumed square).

    Returns:
        tuple[float, float]: (latitude, longitude) of the pixel center area,
            in WGS84 degrees.

    Note:
        This is an approximate, flat (equirectangular) mapping: ~111 km per
        degree, with longitude scaled by cos(lat) at the AOI center. Good
        enough for small AOIs; for large or high-latitude areas a true inverse
        of the grid's affine transform / CRS would be more accurate. It also
        uses the single half-side `radius_km` for both axes; if create_bbox
        makes the box square on the ground (also scaling longitude by cos lat),
        the two conventions are consistent.
    """
    
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(lat))

    north = lat + radius_km / km_per_deg_lat
    south = lat - radius_km / km_per_deg_lat
    east = lon + radius_km / km_per_deg_lon
    west = lon - radius_km / km_per_deg_lon

    hotspot_lat = north - (y / image_size) * (north - south)
    hotspot_lon = west + (x / image_size) * (east - west)
    return hotspot_lat, hotspot_lon
