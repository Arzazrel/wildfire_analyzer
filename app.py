"""
Advanced WildFireRisk — Streamlit application.

Two interaction modes:
    * "Analyze" (heavy): resolves the AOI, downloads + reprojects the
      Sentinel-2 mosaic and WorldCover, masks, computes the spectral indices
      (NDVI/EVI/NDMI) and the dryness factor D and the WorldCover multiplier
      L. All of this is EXPENSIVE and is cached in st.session_state.
    * Weight change (light): when only the weights (wd/wf/alpha), the
      amplification gain, the stretch toggle or the number of points change,
      the app does NOT re-download anything. It reuses the cached NDVI/EVI/D/L
      and recomputes ONLY fuel F (cheap), the base risk W and the advanced
      risk W_adv, plus hotspot extraction and diagnostics.

Streamlit reruns the whole script on every widget change. We exploit that:
the heavy stage writes its results into st.session_state["data"]; the light
stage runs on every rerun from that cache using the CURRENT weight values.
"""

import numpy as np
import streamlit as st

from src.indices import compute_ndvi, compute_evi, compute_ndmi
from src.wildfire import (
    fuel_load, dryness, wildfire_risk, advanced_wildfire_risk,
    percentile_stretch,
)
from src.geocoder import location_to_coordinates, parse_coordinates
from src.utils import create_bbox, build_destination_grid
from src.downloader import load_required_bands
from src.visualization import (
    show_map, create_rgb_image, show_rgb_with_points, show_worldcover,
    show_distribution,
)
from src.hotspots import extract_hotspots, extract_coldspots, pixel_to_latlon
from src.worldcover import convert_labels_to_multiplier
from src.worldcover_downloader import download_worldcover
from src.cloud_mask import build_cloud_mask, coverage_mask, apply_mask
from src.exporter import build_records, to_csv, to_geojson, to_json
from src.stats import distribution, saturation_report, tie_counts
from src.constants import (
    DEFAULT_ALPHA, DEFAULT_DRYNESS_WEIGHT, DEFAULT_CROP_SIZE,
)


def caption_bullets(lines):
    """Render Markdown bullets with minimal inter-item spacing."""
    st.markdown("\n".join(f"- {ln}" for ln in lines))


# ------------------------------ Layout ------------------------------
st.set_page_config(layout="wide")
st.title("Advanced WildFireRisk")

st.sidebar.header("Parameters")

input_mode = st.sidebar.radio("Area input mode", ["Place name", "Coordinates"])
if input_mode == "Place name":
    location = st.sidebar.text_input("Location", "Monte Amiata")
    coord_text = None
else:
    coord_text = st.sidebar.text_input("Coordinates (lat, lon)",
                                       "42.8900, 11.6200")
    location = None
with st.sidebar.expander("What is the area input mode?"):
    st.markdown(
        "Defines the **centre** of the analysis area.\n\n"
        "- **Place name** — type a location (e.g. *Monte Amiata*); it is "
        "geocoded to coordinates automatically.\n"
        "- **Coordinates** — enter `latitude, longitude` directly for precise "
        "control or for places without a clear name."
    )

use_cloud_mask = st.sidebar.checkbox("Apply cloud mask", value=True)
with st.sidebar.expander("What is the cloud mask?"):
    st.markdown(
        "Uses Sentinel-2's Scene Classification Layer (SCL) to **remove "
        "clouds, cloud shadows and snow** from the analysis, so they don't "
        "corrupt the indices. Masked pixels become invalid (NaN) and are "
        "excluded from the metric and ranking.\n\n"
        "Keep it **on** normally. Turning it off shows the raw scene but "
        "clouds will distort the risk map. (Nodata pixels outside the scene "
        "footprint are always excluded regardless of this toggle.)"
    )

st.sidebar.text(
    "Map parameters.\n"
    "Sentinel-2: B02 B03 B04 B08 = 10 m/px, B11 = 20 m/px.\n"
    "WorldCover = 10 m/px. All layers reprojected to one common grid."
)
radius_km = st.sidebar.slider("Radius [km] (square area)", 1, 20, 5)
crop_size = st.sidebar.slider("Crop size (pixels, square)",
                              128, 1024, DEFAULT_CROP_SIZE, step=128)
st.sidebar.text("Recommended: 10km/512 or 20km/1024")
with st.sidebar.expander("What are radius and crop size?"):
    st.markdown(
        "- **Radius [km]** — half the side of the square analysis area around "
        "the centre. A larger radius covers more ground but each pixel spans "
        "more metres (unless you also raise the crop size).\n"
        "- **Crop size** — the number of pixels per side of the output "
        "raster. Higher = finer spatial detail, but slower download and "
        "processing.\n\n"
        "Together they set the **ground resolution**: roughly "
        "`(2 × radius) / crop_size` km per pixel. The recommended pairs "
        "(10 km / 512, 20 km / 1024) keep detail near Sentinel-2's native "
        "10 m."
    )

# ---------------- WEIGHTS: two mutually-updating sliders ----------------
# Fuel weight (wf) and dryness weight (wd) must always sum to 1. We show TWO
# real sliders and keep them in sync: moving one triggers a callback that
# recomputes the other as (1 - moved) and writes it back into its slider, so
# the second slider VISUALLY moves too. State lives in st.session_state.
if "wd" not in st.session_state:
    st.session_state["wd"] = DEFAULT_DRYNESS_WEIGHT
    st.session_state["wf"] = 1.0 - DEFAULT_DRYNESS_WEIGHT


def _sync_from_wd():
    # User moved the dryness slider -> fuel becomes the complement.
    st.session_state["wf"] = round(1.0 - st.session_state["wd"], 2)


def _sync_from_wf():
    # User moved the fuel slider -> dryness becomes the complement.
    st.session_state["wd"] = round(1.0 - st.session_state["wf"], 2)


st.sidebar.markdown("**WildFireRisk weights** (wd + wf = 1)")
alpha = st.sidebar.slider("Fuel alpha (NDVI vs EVI mix)", 0.0, 1.0,
                          DEFAULT_ALPHA)
with st.sidebar.expander("What is the fuel alpha?"):
    st.markdown(
        "The **fuel load** is built from two vegetation indices, NDVI and "
        "EVI. Alpha sets how much each contributes:\n\n"
        "`F = alpha · NDVI + (1 − alpha) · EVI`\n\n"
        "- alpha = 1 → only NDVI (sensitive, but saturates over dense "
        "canopy)\n"
        "- alpha = 0 → only EVI (saturates less on thick forest)\n\n"
        "This is **not** the fuel *weight* — it only balances the two indices "
        "*inside* the fuel term."
    )
st.sidebar.slider("Dryness weight (wd)", 0.0, 1.0, step=0.05,
                  key="wd", on_change=_sync_from_wd)
st.sidebar.slider("Fuel weight (wf)", 0.0, 1.0, step=0.05,
                  key="wf", on_change=_sync_from_wf)
wd = st.session_state["wd"]
wf = st.session_state["wf"]
st.sidebar.caption(f"wd = **{wd:.2f}**  +  wf = **{wf:.2f}**  =  {wd + wf:.2f}")
with st.sidebar.expander("What are the dryness / fuel weights?"):
    st.markdown(
        "The base risk combines **fuel** (available biomass) and **dryness** "
        "(how flammable it is) with a weighted geometric mean. These two "
        "weights are the **exponents** and always sum to 1 — moving one "
        "slider moves the other automatically.\n\n"
        "- Higher **wd** → dryness matters more (favour dry areas).\n"
        "- Higher **wf** → fuel matters more (favour high-biomass areas).\n\n"
        "It's a geometric mean, so **both** factors must be present: no fuel "
        "or no dryness → low risk regardless of the weights."
    )

amp_gain = st.sidebar.slider("Semantic amplification gain", 0.0, 1.0, 0.5,
                             step=0.05)
with st.sidebar.expander("What is the semantic amplification gain?"):
    st.markdown(
        "After the base risk, land cover (WorldCover) adjusts it: fuel-bearing "
        "classes (forest, shrub, grass) get **boosted**. This gain sets how "
        "**strong** that boost is.\n\n"
        "Each such pixel is pushed toward the ceiling by a fraction "
        "`gain · L` of its remaining headroom (it never exceeds the max and "
        "keeps the internal ordering).\n\n"
        "- gain = 0 → no boost from land cover\n"
        "- gain = 1 → maximum boost\n\n"
        "**Higher** makes forests stand out more but the map tends to "
        "saturate; **lower** preserves contrast between similar areas. "
        "(It affects only amplification, not the hard exclusions of "
        "water/snow/urban.)"
    )

use_stretch = st.sidebar.checkbox(
    "Relative contrast stretch (ranking)", value=False
)
# Explanatory HUD for the stretch toggle: what it is and when to use it.
with st.sidebar.expander("What is the relative contrast stretch?"):
    st.markdown(
        "In very **homogeneous scenes** (e.g. almost all forest) most pixels "
        "share nearly the same high risk value, so the top-N points are "
        "picked almost at random from a large equal-rank set.\n\n"
        "This option **redistributes the contrast**: it remaps the "
        "`[2nd, 99.8th]` percentile range of the map onto the full "
        "`[-1, 1]`, so the *relative* maxima — the riskiest points **within "
        "this specific scene** — stand out and can be ranked.\n\n"
        "**Trade-off:** it changes the *absolute* meaning of the values "
        "(a +1 no longer means \"maximum risk in absolute terms\", but "
        "\"highest in this scene\"). Keep it **off** for fixed-threshold "
        "decisions comparable across scenes; turn it **on** for relative "
        "prioritization inside a uniform area."
    )

n_points = st.sidebar.slider("Number of hot/cold spots", 5, 25, 10)
with st.sidebar.expander("What is the number of hot/cold spots?"):
    st.markdown(
        "How many **hotspots** (highest-risk points to explore first) and "
        "**coldspots** (lowest-risk points to avoid) to extract and list.\n\n"
        "Points are spaced apart (non-maximum suppression) so they don't "
        "cluster. Raising this gives more candidate locations for the drone "
        "swarm; it does not change the risk map itself."
    )

run = st.sidebar.button("Analyze (download data)")


# ============================================================================
# HEAVY STAGE — only when "Analyze" is pressed. Caches NDVI/EVI/D/L/RGB/meta.
# ============================================================================
def run_heavy_stage():
    try:
        if input_mode == "Place name":
            st.write("Geocoding...")
            lat, lon, canonical = location_to_coordinates(location)
            st.write(f"Matched: {canonical}")
        else:
            lat, lon = parse_coordinates(coord_text)
            st.write(f"Using coordinates: {lat:.4f}, {lon:.4f}")
    except ValueError as e:
        st.error(str(e))
        return None

    st.write(f"Lat={lat:.4f}  Lon={lon:.4f}")

    bbox = create_bbox(lat, lon, radius_km)
    grid = build_destination_grid(bbox, lat, lon, crop_size)

    st.write("Downloading + reprojecting Sentinel-2...")
    try:
        bands = load_required_bands(grid, bbox)
    except Exception as e:
        st.error(f"Sentinel-2 download failed: {e}")
        return None

    add_offset = bands["add_offset"]
    quantification = bands["quantification"]

    st.write("Downloading + reprojecting WorldCover...")
    labels = download_worldcover(grid, bbox)
    worldcover_available = labels is not None

    blue, green, red = bands["B02"], bands["B03"], bands["B04"]
    nir, swir, scl = bands["B08"], bands["B11"], bands["SCL"]

    cover = coverage_mask(blue, green, red, nir, swir)
    valid = (cover & build_cloud_mask(scl)) if use_cloud_mask else cover

    blue = apply_mask(blue, valid)
    green = apply_mask(green, valid)
    red = apply_mask(red, valid)
    nir = apply_mask(nir, valid)
    swir = apply_mask(swir, valid)

    rgb = create_rgb_image(red, green, blue)
    ndvi = compute_ndvi(red, nir, add_offset, quantification)
    evi = compute_evi(blue, red, nir, add_offset, quantification)
    ndmi = compute_ndmi(nir, swir, add_offset, quantification)

    D = dryness(ndmi)                          # weight-independent
    L = convert_labels_to_multiplier(labels) if worldcover_available else None

    return {
        "lat": lat, "lon": lon, "radius_km": radius_km, "crop_size": crop_size,
        "rgb": rgb, "ndvi": ndvi, "evi": evi, "D": D, "L": L, "labels": labels,
        "worldcover_available": worldcover_available,
        "valid_pct": float(np.mean(valid) * 100.0),
        "bands_meta": {
            "scene_id": bands["scene_id"],
            "scene_ids": bands.get("scene_ids", []),
            "scene_details": bands.get("scene_details", []),
            "date": bands["date"],
            "cloud_cover": bands["cloud_cover"],
            "coverage_pct": bands.get("coverage_pct", 100.0),
            "add_offset": add_offset,
            "quantification": quantification,
        },
    }


if run:
    result = run_heavy_stage()
    if result is not None:
        st.session_state["data"] = result


# ============================================================================
# LIGHT STAGE — runs on EVERY rerun if data is cached. Recomputes ONLY the
# weight-dependent parts (F, W, W_adv, ranking, diagnostics). No re-download.
# ============================================================================
if "data" not in st.session_state:
    st.info("Set the area and parameters, then press **Analyze** to download "
            "the data. After that, changing the weights recomputes instantly "
            "without re-downloading.")
    st.stop()

d = st.session_state["data"]
lat, lon = d["lat"], d["lon"]
radius_km_c, crop_size_c = d["radius_km"], d["crop_size"]
meta = d["bands_meta"]

st.info(
    f"Primary scene date: {meta['date']}  |  "
    f"Cloud cover: {meta['cloud_cover']:.2f} %  |  "
    f"Mosaic of {len(meta['scene_ids'])} scene(s), coverage "
    f"{meta['coverage_pct']:.1f} %  |  recompute-only mode (weights update "
    "without re-downloading)"
)
if meta["coverage_pct"] < 99.0:
    st.warning(f"AOI coverage is {meta['coverage_pct']:.1f}%: some pixels "
               "remain nodata.")
if not d["worldcover_available"]:
    st.warning("WorldCover unavailable: advanced risk = base risk.")

# --- Mosaic composition table: which scenes, when, and how much each filled ---
details = meta.get("scene_details", [])
if details:
    with st.expander(
        f"Mosaic composition — {len(details)} Sentinel-2 scene(s) used "
        f"(how recent and how mixed the data is)", expanded=False
    ):
        st.markdown(
            "The image is a **cloud-aware mosaic**: scenes are added newest "
            "and clearest first, each filling only the pixels still missing. "
            "The table shows, per scene, its acquisition **date**, its own "
            "**cloud cover**, the **share of the AOI it contributed**, and the "
            "**cumulative coverage** reached after adding it."
        )
        table_rows = [
            {
                "order": i + 1,
                "date": s["date"],
                "scene_cloud_%": s["cloud_cover"],
                "contributed_%": s["contribution_pct"],
                "cumulative_%": s["cumulative_pct"],
                "scene_id": s["scene_id"],
            }
            for i, s in enumerate(details)
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        # Compact recency summary.
        dates = sorted({s["date"] for s in details if s["date"]})
        if dates:
            if len(dates) == 1:
                st.caption(f"All data from a single date: {dates[0]}.")
            else:
                st.caption(
                    f"Data spans {len(dates)} dates, from {dates[0]} "
                    f"(oldest) to {dates[-1]} (newest). The primary "
                    f"(most-covering, clearest-recent) scene is "
                    f"{meta['date']}."
                )

# Weight-dependent recompute (fast; reuses cached NDVI/EVI/D/L, no download).
F = fuel_load(d["ndvi"], d["evi"], alpha)       # depends on alpha
D = d["D"]
W = wildfire_risk(D, F, wd, wf)                  # depends on wd/wf
if d["worldcover_available"]:
    W_adv = advanced_wildfire_risk(W, d["L"], amp_gain=amp_gain)  # depends on gain
else:
    W_adv = W
W_rank = percentile_stretch(W_adv) if use_stretch else W_adv

hotspots = extract_hotspots(W_rank, n_points=n_points, min_distance=25)
coldspots = extract_coldspots(W_rank, n_points=n_points, min_distance=25)
dist = distribution(W_rank, bins=20)
sat = saturation_report(W_rank)
hot_ties = tie_counts(W_rank, hotspots)
cold_ties = tie_counts(W_rank, coldspots)

st.subheader("Sentinel-2 RGB + Ranked Hotspots / Coldspots")
st.pyplot(show_rgb_with_points(d["rgb"], hotspots, coldspots))

if sat["high_pct"] >= 20.0:
    st.warning(f"{sat['high_pct']:.1f}% of valid pixels are at the maximum "
               f"({sat['high_count']} px). The top {n_points} hotspots are "
               "drawn from a large equal-rank set.")
if sat["low_pct"] >= 20.0:
    st.warning(f"{sat['low_pct']:.1f}% of valid pixels are at the minimum "
               f"({sat['low_count']} px), mostly hard-excluded land cover.")

st.subheader("Advanced Risk Distribution")
st.pyplot(show_distribution(dist))


def latlon(x, y):
    return pixel_to_latlon(x, y, lat, lon, radius_km_c, crop_size_c)


records = build_records(hotspots, coldspots, latlon)
hot_rows = [dict(r, equal_value_pixels=t)
            for r, t in zip([x for x in records if x["kind"] == "hotspot"],
                            hot_ties)]
cold_rows = [dict(r, equal_value_pixels=t)
             for r, t in zip([x for x in records if x["kind"] == "coldspot"],
                             cold_ties)]

col_h, col_c = st.columns(2)
with col_h:
    st.subheader("Top Hotspots (priority)")
    st.dataframe(hot_rows, use_container_width=True)
with col_c:
    st.subheader("Top Coldspots (avoid)")
    st.dataframe(cold_rows, use_container_width=True)

metadata = {
    "scene_id": meta["scene_id"], "scene_ids": meta["scene_ids"],
    "coverage_pct": meta["coverage_pct"], "date": meta["date"],
    "cloud_cover_pct": meta["cloud_cover"],
    "valid_pixels_pct": round(d["valid_pct"], 2),
    "center_lat": lat, "center_lon": lon, "radius_km": radius_km_c,
    "crop_size": crop_size_c, "worldcover_used": d["worldcover_available"],
    "weights": {"alpha": alpha, "dryness": wd, "fuel": wf, "amp_gain": amp_gain},
    "saturation": sat,
}
st.subheader("Export")
e1, e2, e3 = st.columns(3)
with e1:
    st.download_button("Download CSV", data=to_csv(records),
                       file_name="wildfire_points.csv", mime="text/csv")
with e2:
    st.download_button("Download GeoJSON", data=to_geojson(records),
                       file_name="wildfire_points.geojson",
                       mime="application/geo+json")
with e3:
    st.download_button("Download JSON (with metadata)",
                       data=to_json(records, metadata),
                       file_name="wildfire_points.json",
                       mime="application/json")

col1, col2 = st.columns(2)
col3, col4 = st.columns(2)
col5, col6 = st.columns(2)

with col1:
    st.pyplot(show_map(d["ndvi"], "NDVI", cmap="RdYlGn"))
    caption_bullets(["**< 0** water / snow", "**0 – 0.2** bare soil",
                     "**0.2 – 0.4** sparse vegetation",
                     "**0.4 – 0.6** medium vegetation",
                     "**> 0.6** dense vegetation"])
with col3:
    st.pyplot(show_map(D, "Dryness", cmap="RdYlBu_r"))
    caption_bullets(["**high** dry vegetation (more flammable)",
                     "**~0** moderate moisture", "**low** moist vegetation"])
with col5:
    st.pyplot(show_map(W, "WildFireRisk (base)", cmap="RdYlGn_r"))
    caption_bullets(["**-1** ignore area", "**0** neutral area",
                     "**+1** high priority area"])

with col2:
    st.pyplot(show_map(F, "Fuel Load"))
    caption_bullets(["**-1** no fuel", "**0** little vegetation",
                     "**+1** abundant vegetation"])
with col4:
    if d["worldcover_available"]:
        st.pyplot(show_worldcover(d["labels"]))
    else:
        st.info("WorldCover not available for this AOI.")
with col6:
    st.pyplot(show_map(W_adv, "Advanced WildFireRisk", cmap="RdYlGn_r"))
    caption_bullets(["**-1** ignore area", "**0** neutral area",
                     "**+1** high priority area"])

st.subheader("Data Quality & Provenance")
sc1, sc2, sc3, sc4 = st.columns(4)
with sc1:
    st.metric("Scene Date", meta["date"])
with sc2:
    st.metric("Scene Cloud Cover %", round(meta["cloud_cover"], 2))
with sc3:
    st.metric("Valid Pixels %", round(d["valid_pct"], 1))
with sc4:
    st.metric("Hot/Cold spots", f"{len(hotspots)}/{len(coldspots)}")

st.json({
    "scene_id": meta["scene_id"], "scene_ids": meta["scene_ids"],
    "coverage_pct": meta["coverage_pct"],
    "boa_add_offset": meta["add_offset"],
    "boa_quantification": meta["quantification"],
    "worldcover_used": d["worldcover_available"],
    "weights": {"alpha": alpha, "wd": wd, "wf": wf, "amp_gain": amp_gain},
    "pixels_at_max_pct": sat["high_pct"], "pixels_at_min_pct": sat["low_pct"],
    "fuel_range": [float(np.nanmin(F)), float(np.nanmax(F))],
    "base_risk_range": [float(np.nanmin(W)), float(np.nanmax(W))],
    "adv_risk_range": [float(np.nanmin(W_adv)), float(np.nanmax(W_adv))],
})

st.success("Recompute complete (weights applied without re-downloading).")
