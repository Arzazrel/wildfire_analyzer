# WildFireRisk — Satellite Pre-Analysis for Environmental Monitoring

**Open environmental-monitoring tool that turns free Copernicus satellite data into a wildfire-susceptibility map and a ranked list of georeferenced points of interest.**

WildFireRisk analyses any area on Earth from recent, free **Sentinel-2** imagery and **ESA WorldCover** land-cover data, and produces:

- a **risk map** combining available fuel (vegetation biomass) and dryness, corrected by land-cover semantics;
- a ranked list of **hotspots** (high-priority areas to inspect first) and **coldspots** (areas to skip);
- exportable, georeferenced outputs (**CSV / GeoJSON / JSON**) ready to feed other systems.

It is designed as a **pre-analysis / situational-awareness layer**: a fast, cheap, reliable way to decide *where to look first* before committing field resources — from **drone-swarm tasking** and UAV survey planning to civil-protection monitoring, forestry and land management, and research.

---

## Why this tool

Deciding where to concentrate monitoring effort over a wide, remote area is expensive. Ground surveys and drone flights have limited range and battery; sending them blindly wastes time on water bodies, bare rock, towns, or healthy wet vegetation that will almost never be of interest.

WildFireRisk uses **free, global, regularly-updated** Earth-observation data to build prior knowledge of the terrain *before* deployment. The output narrows the search space and points resources where the probability of ignition or spread is highest, so a human operator — or an autonomous planner — can act on evidence instead of guessing.

**Use cases**
- Guiding and pre-configuring **drone / UAV swarms** for environmental surveillance.
- **Wildfire susceptibility** mapping and patrol prioritization for civil protection and forestry.
- General **environmental monitoring**: spotting dry, high-biomass areas; excluding irrelevant land cover; tracking vegetation state over time.
- A reusable **geospatial building block**: the GeoJSON/JSON output drops straight into QGIS, web maps, or a robotics/ROS pipeline.

> The metric was originally designed for wildfire susceptibility, but the architecture (cloud-free mosaic → spectral indices → semantic correction → ranked points) is a general pattern applicable to other monitoring scenarios.

---

## How it works

```
 Area of interest (name or lat/lon)
        │
        ▼
 Build a common UTM grid  ─────────────────────────────--┐
        │                                                │ every layer is
        ▼                                                │ reprojected onto
 Sentinel-2 cloud-aware MOSAIC      ESA WorldCover       │ the SAME grid, so
 (several recent, low-cloud scenes) (land-cover classes) │ pixel (i,j) is the
        │                                   │            │ exact same ground
        ▼                                   │            │ point everywhere
 Cloud + nodata masking                     │            │
        │                                   │            │
        ▼                                   ▼            │
 Spectral indices (NDVI, EVI, NDMI) ─────────────────────┘
        │
        ▼
 Fuel (F) + Dryness (D)  →  Base risk  W = geometric mean(F, D)
        │
        ▼
 Semantic correction with WorldCover  →  Advanced risk  W_adv
        │
        ▼
 Hotspots / Coldspots  +  maps, distribution, exports
```

**Key design points**

- **Cloud-aware mosaic.** A single Sentinel-2 scene may not cover the whole area or may be partly clouded. The tool composes several recent, low-cloud scenes, filling each pixel with the first valid (covered and cloud-clear) observation — newest and clearest first. This removes black/no-data holes and keeps the image fresh.
- **Perfect geometric alignment.** Sentinel-2 (UTM) and WorldCover (WGS84) are reprojected onto one common grid, so a risk pixel and its land-cover label are guaranteed to be the same ground point — essential for the semantic correction to be meaningful.
- **Conjunctive risk.** Fuel and dryness are combined with a weighted geometric mean (an "AND"): high risk requires *both* biomass *and* dryness, not one compensating for the other.
- **Semantic correction.** Land cover excludes out-of-scope classes outright (water, snow, built-up → never a hotspot), suppresses low-interest ones (bare soil, wetlands), and amplifies fuel-bearing ones (forest, shrub, grass).
- **Transparency.** The app reports which scenes were used (date, cloud cover, share contributed), the value distribution, and how many pixels share each point's value — so you know when the "top N" come from a large tie.
- **Interactive & fast.** Data is downloaded once; changing the weights recomputes the risk instantly without re-downloading.

The full methodology (formulas, value ranges, design rationale) is in `documentation/` (IT + EN).

---

## Installation

Requires **Python 3.10+**.

```bash
# 1. clone / download the project, then from its root:
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt
```

> **Note.** The analysis pipeline reads data from the **Microsoft Planetary Computer** (STAC). No API key is required for the public Sentinel-2 and WorldCover collections used by the app — just an internet connection.

### Credentials (optional)

The main app needs **no credentials** — Planetary Computer serves the data openly. A `.env` file with `CLIENT_ID` / `CLIENT_SECRET` is only used by an optional legacy Sentinel Hub downloader (`src/data_loader.py`) kept for reference; you can ignore it for normal use.

---

## Usage

From the project root:

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`. It is a local web app — nothing is uploaded, the processing runs on your machine.

**Workflow**
1. Choose the area: a **place name** (geocoded automatically) or raw **coordinates** (`lat, lon` in decimal degrees).
2. Set the **radius** (half-side of the square area, km) and **crop size** (pixels per side → spatial detail).
3. Press **Analyze** to download and build the mosaic.
4. Explore the maps and the ranked hotspots/coldspots. Adjust the **weights** (dryness vs fuel, land-cover amplification) — the risk recomputes instantly, no re-download.
5. **Export** the points as CSV, GeoJSON or JSON.

Every parameter has an in-app help panel explaining what it does and how to set it.

---

## Output

- **Risk maps** — NDVI, dryness, fuel, base and advanced risk, plus the WorldCover classes and a true-color RGB with the ranked points overlaid.
- **Point lists** — hotspots and coldspots with rank, latitude/longitude, risk value and pixel position.
- **Export formats**
  - `CSV` — simple tabular, opens in any spreadsheet.
  - `GeoJSON` — standard geospatial interchange (QGIS, Leaflet/Mapbox web maps, ROS bridges).
  - `JSON` — points **plus provenance metadata** (scene date, cloud cover, coverage, parameters) for system-to-system use and traceability.

---

## Project structure

```
wildfire_analyzer/
├── app.py                 # Streamlit application (entry point)
├── requirements.txt
├── src/
│   ├── geocoder.py        # place name / coordinates → lat/lon
│   ├── utils.py           # bounding box + common UTM destination grid
│   ├── downloader.py      # Sentinel-2 cloud-aware mosaic (Planetary Computer)
│   ├── worldcover_downloader.py  # ESA WorldCover, reprojected to the grid
│   ├── cloud_mask.py      # cloud (SCL) and nodata/coverage masking
│   ├── indices.py         # NDVI, EVI, NDMI (correct reflectance scaling)
│   ├── wildfire.py        # fuel, dryness, base & advanced risk, stretch
│   ├── worldcover.py      # land-cover class → semantic multiplier L
│   ├── constants.py       # single source of truth (weights, scaling, defaults)
│   ├── hotspots.py        # hotspot/coldspot extraction (NaN-safe, NMS)
│   ├── stats.py           # distribution, saturation and tie diagnostics
│   ├── visualization.py   # matplotlib figures for the app
│   └── exporter.py        # CSV / GeoJSON / JSON serialization
├── test/                  # standalone connectivity / pipeline test scripts
└── documentation/         # methodology & code docs (IT + EN, PDF)
```

Exports are produced in-memory and offered as downloads in the app — the
tool does not write to disk — so there is no runtime output folder to keep.

---

## Data sources & tech

- **Sentinel-2 L2A** (optical multispectral) and **ESA WorldCover 10 m** (land cover), from the European **Copernicus** programme, accessed via the **Microsoft Planetary Computer** STAC catalog.
- Built in **Python** with **Streamlit** (web UI), **rasterio** (geospatial raster I/O & reprojection), **NumPy** (computation), **Matplotlib** (figures) and **geopy** (geocoding).

All satellite data used is **free and open**. Please respect the respective data licenses and attribution (Copernicus / ESA, Microsoft Planetary Computer, OpenStreetMap/Nominatim for geocoding).

---

## Limitations

- WildFireRisk estimates **susceptibility / priority**, not active fires. It is a pre-analysis layer, not a real-time fire-detection system.
- Results depend on recent cloud-free imagery; in persistently cloudy periods coverage or freshness may drop (the app reports this).
- The semantic weights and index thresholds are tuned for Mediterranean/temperate vegetation and can be adjusted in `src/constants.py` for other environments.

---

## License & author

Developed by **Arzazrel**

Copyright (C) 2026 Arzazrel.

This program is free software: you can redistribute it and/or modify it under
the terms of the **GNU General Public License v3.0** as published by the Free
Software Foundation. It is distributed in the hope that it will be useful, but
**WITHOUT ANY WARRANTY**; without even the implied warranty of MERCHANTABILITY
or FITNESS FOR A PARTICULAR PURPOSE. See the [`LICENSE`](LICENSE) file for the
full text, or <https://www.gnu.org/licenses/gpl-3.0.html>.

> GPLv3 is a strong copyleft license: any distributed derivative must also be
> released as open source under GPLv3, with its source code made available.

Note: this license covers the project's own code. The satellite data it uses
(Copernicus / ESA, via Microsoft Planetary Computer) and the geocoding service
(OpenStreetMap / Nominatim) have their own separate terms — respect those when
redistributing results.
