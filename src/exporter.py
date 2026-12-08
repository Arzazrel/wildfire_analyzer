"""
Export utilities for hotspot / coldspot lists.

Returns serialized payloads as in-memory strings/bytes (not files on disk)
so they can be wired directly to Streamlit download buttons. Each export
carries scene provenance (date, scene id, cloud cover) so a downstream
autonomous system can trust and trace the data.

Formats:
    CSV     : simple tabular, universal.
    GeoJSON : standard geospatial interchange (QGIS, web maps, ROS bridges).
    JSON    : structured payload incl. metadata, for system-to-system use.
"""

import io
import json
import csv


def _records(points, lat_lon_fn, kind):
    """
    Turn raw pixel points into flat, georeferenced dict records.

    Each input point is a pixel location with a risk value; this adds a 1-based
    rank (points are assumed already ordered best-first), converts the pixel
    coordinates to geographic lat/lon, and tags the kind. Values are rounded
    for compact, stable output.

    Args:
        points (list[dict]): points as {"x": int, "y": int, "risk": float},
            in ranking order (first = rank 1).
        lat_lon_fn (callable): function (x, y) -> (lat, lon) that converts a
            pixel position into geographic coordinates (WGS84 degrees).
        kind (str): "hotspot" or "coldspot"; stored in each record's "kind"
            field to distinguish the two sets after they are merged.

    Returns:
        list[dict]: one record per point, each with:
            "rank" (int, 1-based), "kind" (str), "latitude" (float, 6 dp),
            "longitude" (float, 6 dp), "risk" (float, 4 dp),
            "pixel_x" (int), "pixel_y" (int).
    """
    
    records = []
    for rank, p in enumerate(points, start=1):
        lat, lon = lat_lon_fn(p["x"], p["y"])
        records.append(
            {
                "rank": rank,
                "kind": kind,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "risk": round(float(p["risk"]), 4),
                "pixel_x": int(p["x"]),
                "pixel_y": int(p["y"]),
            }
        )
    return records


def build_records(hotspots, coldspots, lat_lon_fn):
    """
    Combine hotspots and coldspots into one flat list of georeferenced records.

    Hotspots come first, then coldspots; each group is ranked independently
    (both restart at rank 1) and tagged via the "kind" field. This single list
    is the common input to all three serializers below.

    Args:
        hotspots (list[dict]): points {"x","y","risk"}, ranking order.
        coldspots (list[dict]): points {"x","y","risk"}, ranking order.
        lat_lon_fn (callable): (x, y) -> (lat, lon) pixel-to-geographic mapper.

    Returns:
        list[dict]: hotspot records followed by coldspot records (see
            `_records` for the per-record schema).
    """
    
    return (
        _records(hotspots, lat_lon_fn, "hotspot")
        + _records(coldspots, lat_lon_fn, "coldspot")
    )


def to_csv(records):
    """
    Serialize records to a CSV string.

    Columns are taken from the first record's keys (rank, kind, latitude,
    longitude, risk, pixel_x, pixel_y), with a header row. Universal, tabular
    format, easy to open in Excel or a spreadsheet.

    Args:
        records (list[dict]): the flat records from `build_records`.

    Returns:
        str: the CSV text (header + one row per record), or "" if `records`
            is empty.
    """
    
    buf = io.StringIO()
    if not records:
        return ""
    writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def to_geojson(records):
    """
    Serialize records to a GeoJSON FeatureCollection string.

    Each record becomes a Point Feature. The geometry uses the lat/lon of the
    record; everything else (rank, kind, risk, pixel_x, pixel_y) is carried in
    the feature's "properties", while latitude/longitude are dropped from
    properties since they already live in the geometry. GeoJSON is the standard
    for geospatial interchange, so the output drops straight into QGIS, web
    maps (Leaflet/Mapbox) or a ROS bridge.

    Args:
        records (list[dict]): the flat records from `build_records`.

    Returns:
        str: a GeoJSON FeatureCollection, pretty-printed (indent 2).

    Note:
        GeoJSON coordinates are in [longitude, latitude] order (x, y) — the
        reverse of the usual "lat, lon" convention — so they are emitted as
        [r["longitude"], r["latitude"]].
    """
    
    features = []
    for r in records:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    # GeoJSON is [lon, lat] order.
                    "coordinates": [r["longitude"], r["latitude"]],
                },
                "properties": {
                    k: v
                    for k, v in r.items()
                    if k not in ("latitude", "longitude")
                },
            }
        )
    fc = {"type": "FeatureCollection", "features": features}
    return json.dumps(fc, indent=2)


def to_json(records, metadata):
    """
    Serialize records plus run metadata to a structured JSON string.

    Unlike CSV/GeoJSON, this format bundles the points together with the
    provenance of the run, so a downstream system can trust and trace where
    the data came from. The output is an object with two top-level keys:
    "metadata" and "points".

    Args:
        records (list[dict]): the flat records from `build_records`, placed
            under "points".
        metadata (dict): run/scene provenance placed under "metadata", e.g.:
            {"scene_id": ..., "date": ..., "cloud_cover": ...,
             "valid_pixels_pct": ..., "center_lat": ..., "center_lon": ...,
             "radius_km": ..., "crop_size": ...}

    Returns:
        str: a JSON object {"metadata": ..., "points": [...]}, pretty-printed
            (indent 2), for system-to-system use.
    """
    
    payload = {"metadata": metadata, "points": records}
    return json.dumps(payload, indent=2)
