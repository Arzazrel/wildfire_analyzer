"""
Sentinel-2 L2A downloader + MOSAIC (Microsoft Planetary Computer backend).

Why a mosaic:
Sentinel-2 is not a seamless global layer: it is made of individual scenes,
each with its own footprint. A single scene may not cover the whole AOI
(the square can straddle a tile edge or two adjacent tiles), leaving nodata
corners that show up as black in the RGB. 
WorldCover, being a continuous global mosaic, never has this problem,
which is exactly why it looks full while a single Sentinel scene does not.

The fix is to build our OWN mosaic: download several recent, low-cloud scenes
and fill the common grid pixel-by-pixel, taking for each pixel the first VALID
observation (covered AND cloud-clear) in priority order (recent + clear first). 
This removes the holes in almost all cases and is robust to tile boundaries, 
which are an acquisition artefact, not a property of the terrain.

Homogeneity across scenes:
Different scenes may use different processing baselines (hence different BOA
offsets). To compose them safely, each scene is converted to physical
REFLECTANCE before being merged. The returned bands are therefore already in
reflectance, and `add_offset`/`quantification` are returned as identity
(0 / 1) so downstream `to_reflectance` is a no-op.
"""

import time

import requests
import numpy as np
import planetary_computer
import rasterio

from rasterio.warp import reproject, Resampling
# project imports 
from src.constants import S2_BOA_ADD_OFFSET, S2_QUANTIFICATION_VALUE
from src.cloud_mask import CLOUD_CLASSES, SCL_NODATA


SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

# Continuous bands (reflectance) -> bilinear. SCL handled separately (nearest).
CONT_BANDS = ["B02", "B03", "B04", "B08", "B11"]

_NODATA_CONT = np.nan   # uncovered pixels in continuous bands
_NODATA_SCL = 0         # SCL's own "no data" class


def search_scenes(bbox, max_cloud=80, limit=30, recent_n=12):
    """
    Search candidate Sentinel-2 scenes and return them in the order the mosaic
    should consume them: recent first, then clearest first within the recent
    window, so the composite is filled mostly from fresh, low-cloud data.

    Args:
        bbox (list[float]): area of interest as [west, south, east, north] in
            WGS84 degrees. Used as the STAC spatial filter: only scenes
            intersecting this rectangle are returned.
        max_cloud (int): maximum scene-level cloud cover (%) to accept. Scenes
            cloudier than this are excluded by the query (default 80).
        limit (int): maximum number of candidate scenes to fetch from the
            catalog (default 30).
        recent_n (int): size of the "recent window". After sorting newest
            first, only the top `recent_n` scenes are kept, then re-sorted by
            cloud cover. This keeps the mosaic temporally fresh (freshness
            matters for wildfire) while still preferring the clearer scenes
            among the recent ones (default 12).

    Returns:
        list[dict]: STAC scene features (dicts), priority-ordered for the
            mosaic (recent window, clearest first). Guaranteed non-empty here;
            emptiness is turned into a ValueError below.

    Raises:
        ValueError: if no scene matches the area and cloud filter.
        requests.HTTPError: if the STAC request fails.
    """
    
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": bbox,
        "limit": limit,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "sortby": [{"field": "properties.datetime", "direction": "desc"}],
    }
    r = requests.post(SEARCH_URL, json=payload, timeout=60)
    r.raise_for_status()

    features = r.json().get("features", [])
    if not features:
        raise ValueError("No Sentinel-2 scene found for this area / filters.")

    # Newest first (defensive, in case the server ignores sortby).
    features.sort(
        key=lambda x: x["properties"].get("datetime", ""), reverse=True
    )
    recent = features[:recent_n]
    # Within the recent window, clearer scenes first -> better fill quality.
    recent.sort(key=lambda x: x["properties"].get("eo:cloud_cover", 100))
    return recent


def _scene_radiometry(scene):
    """
    Extract the radiometric scaling of a scene: (BOA_ADD_OFFSET,
    BOA_QUANTIFICATION_VALUE).

    These convert raw Digital Numbers to physical reflectance via
    (DN + offset) / quant. Different processing baselines use different
    values, so they are read per scene from the STAC metadata (trying the
    several key spellings seen across providers) and fall back to the project
    defaults when absent or malformed.

    Args:
        scene (dict): a STAC scene feature.

    Returns:
        tuple[float, float]: (offset, quantification) for this scene.
    """
    
    props = scene.get("properties", {})
    offset = (props.get("s2:boa_add_offset")
              or props.get("boa_add_offset")
              or props.get("earthsearch:boa_offset"))
    quant = (props.get("s2:boa_quantification_value")
             or props.get("boa_quantification_value"))
    try:
        offset = float(offset)
    except (TypeError, ValueError):
        offset = S2_BOA_ADD_OFFSET
    try:
        quant = float(quant)
    except (TypeError, ValueError):
        quant = S2_QUANTIFICATION_VALUE
    return offset, quant


def _reproject(asset_href, dst_crs, dst_transform, width, height,resampling, nodata):
    """
    Read one band asset (a Cloud-Optimized GeoTIFF) and reproject it onto the
    common destination grid. Pixels of the grid not covered by the source are
    left as `nodata`. Retries a few times on transient network/read errors.

    Args:
        asset_href (str): URL of the band asset (signed before reading).
        dst_crs: target CRS of the common grid (local UTM).
        dst_transform: affine transform of the common grid.
        width, height (int): output grid size in pixels.
        resampling (rasterio.warp.Resampling): bilinear for continuous bands,
            nearest for the categorical SCL.
        nodata: fill value for uncovered destination pixels (NaN for
            continuous bands, 0 for SCL).

    Returns:
        numpy.ndarray: the band reprojected onto the grid, shape
            (height, width), dtype float32.

    Raises:
        Exception: re-raised after the last failed retry.
    """
    
    signed = planetary_computer.sign(asset_href)
    retries = 5
    for i in range(retries):
        try:
            with rasterio.open(signed) as src:
                dst = np.full((height, width), nodata, dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst,
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=dst_transform, dst_crs=dst_crs,
                    resampling=resampling, dst_nodata=nodata,
                )
                return dst
        except Exception as e:
            print(f"Retry {i + 1}/{retries} for band reprojection")
            if i == retries - 1:
                raise e
            time.sleep(3)


def load_required_bands(grid, bbox, max_fill=0.999):
    """
    Build a cloud-aware Sentinel-2 mosaic of the required bands on the common
    grid.

    Iterates over the priority-ordered scenes. For each scene it reprojects
    its bands onto the grid, converts the continuous bands to physical
    reflectance, and fills ONLY the pixels still missing in the composite,
    using that scene's valid observations (covered AND cloud-clear per SCL).
    It stops as soon as coverage reaches `max_fill`, or when the scenes run
    out. Because scenes are consumed recent-and-clear first, each pixel ends
    up holding the freshest cloud-free observation available for it.

    Args:
        grid (tuple): the common destination grid, as
            (dst_crs, dst_transform, width, height, dst_bounds), from
            utils.build_destination_grid. All bands are reprojected onto it,
            so every returned array is pixel-aligned with WorldCover.
        bbox (list[float]): [west, south, east, north] WGS84, used only for
            the STAC scene search.
        max_fill (float): coverage fraction (0-1) at which to stop adding
            scenes. Default 0.999 (stop once ~100% of the AOI is filled).

    Returns:
        dict: the composed mosaic plus provenance metadata. Keys:

          Raster layers, each a (height, width) array aligned to `grid`:
            "B02","B03","B04","B08","B11" : float32 reflectance bands. Pixels
                never covered by any valid scene remain NaN (nodata). Values
                are already physical reflectance (each scene was scaled with
                its own offset/quant before merging), so no further scaling is
                needed downstream.
            "SCL" : float32 Scene Classification Layer of the chosen
                observation at each pixel; uncovered pixels are 0 (SCL nodata).

          Provenance / metadata (scalars and lists, not rasters):
            "scene_id" (str): id of the primary scene (the first consumed,
                i.e. the clearest among the most recent), or "none" if empty.
            "scene_ids" (list[str]): ids of every scene that contributed at
                least one pixel, in the order they were used.
            "scene_details" (list[dict]): one entry per contributing scene,
                for the UI provenance table, each with:
                    "scene_id", "date" (YYYY-MM-DD), "cloud_cover" (scene %),
                    "contribution_pct" (share of the whole AOI this scene
                        filled), "cumulative_pct" (total coverage reached
                        after adding it).
            "date" (str): acquisition date (YYYY-MM-DD) of the primary scene.
            "cloud_cover" (float): scene-level cloud cover (%) of the primary
                scene.
            "coverage_pct" (float): percentage of the AOI actually filled by
                the mosaic (may be < 100 if no recent scene covered a corner).
            "add_offset" (float): 0.0 — identity, because bands are already
                reflectance (keeps downstream `to_reflectance` a no-op).
            "quantification" (float): 1.0 — identity, same reason.
    """
    
    dst_crs, dst_transform, width, height, _ = grid
    scenes = search_scenes(bbox)

    # Composite accumulators: NaN = not yet filled.
    comp = {b: np.full((height, width), np.nan, dtype=np.float32)
            for b in CONT_BANDS}
    comp_scl = np.full((height, width), SCL_NODATA, dtype=np.float32)
    filled = np.zeros((height, width), dtype=bool)  # pixel decided yet?

    used_ids = []
    scene_details = []          # per-scene provenance for the UI
    primary_date = None
    primary_cloud = None
    total_px = float(width * height)

    for scene in scenes:
        if filled.mean() >= max_fill:
            break

        assets = scene["assets"]
        offset, quant = _scene_radiometry(scene)

        # Reproject SCL first to know which pixels are valid in this scene.
        scl = _reproject(assets["SCL"]["href"], dst_crs, dst_transform,
                         width, height, Resampling.nearest, _NODATA_SCL)

        # Valid-in-this-scene = covered (SCL != nodata) AND not a cloud class.
        scene_valid = scl != SCL_NODATA
        for c in CLOUD_CLASSES:
            scene_valid &= (scl != c)

        # Pixels this scene can contribute = valid here AND not yet filled.
        contribute = scene_valid & (~filled)
        if not contribute.any():
            continue

        # Reproject continuous bands, convert to reflectance, fill the gaps.
        for b in CONT_BANDS:
            arr = _reproject(assets[b]["href"], dst_crs, dst_transform,
                             width, height, Resampling.bilinear, _NODATA_CONT)
            refl = (arr + offset) / quant            # -> physical reflectance
            comp[b][contribute] = refl[contribute]

        comp_scl[contribute] = scl[contribute]
        filled |= contribute

        # How much of the WHOLE AOI this scene actually filled (its share).
        contributed_px = int(contribute.sum())
        scene_details.append({
            "scene_id": scene["id"],
            "date": scene["properties"].get("datetime", "")[:10],
            "cloud_cover": round(
                scene["properties"].get("eo:cloud_cover", -1), 2),
            "contribution_pct": round(contributed_px / total_px * 100.0, 1),
            "cumulative_pct": round(filled.mean() * 100.0, 1),
        })

        used_ids.append(scene["id"])
        if primary_date is None:                      # first (clearest-recent)
            primary_date = scene["properties"].get("datetime", "")[:10]
            primary_cloud = scene["properties"].get("eo:cloud_cover", -1)

        print(f"Scene {scene['id']} -> coverage now {filled.mean()*100:.1f}%")

    bands = {b: comp[b] for b in CONT_BANDS}
    bands["SCL"] = comp_scl
    bands["scene_id"] = used_ids[0] if used_ids else "none"
    bands["scene_ids"] = used_ids
    bands["scene_details"] = scene_details      # detailed per-scene provenance
    bands["date"] = primary_date or ""
    bands["cloud_cover"] = primary_cloud if primary_cloud is not None else -1
    bands["coverage_pct"] = float(filled.mean() * 100.0)
    # Bands are already reflectance -> identity radiometry downstream.
    bands["add_offset"] = 0.0
    bands["quantification"] = 1.0
    return bands
