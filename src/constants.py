"""
Project constants — SINGLE SOURCE OF TRUTH.

This file centralizes every tunable constant of the pipeline:
    - ESA WorldCover label -> (human name, semantic weight L)
    - Sentinel-2 radiometric scaling (scale + offset)
    - Default WildFireRisk weights
    - Default geometric parameters

design decision:
Everything semantic now lives HERE and `worldcover.py` only consumes this table.
"""

# ---------------------------------------------------------------------------
# Sentinel-2 L2A radiometric scaling
# ---------------------------------------------------------------------------
#
# Sentinel-2 L2A surface reflectance is stored as integers (Digital Numbers).
# Conversion to physical reflectance in [0, 1] is:
#
#       reflectance = (DN + BOA_ADD_OFFSET) / BOA_QUANTIFICATION_VALUE
#
# For Processing Baseline >= 04.00 (acquisitions from 2022-01-25 onward),
# ESA introduced an additive offset of -1000. Ignoring it biases every band
# by +0.1 reflectance and distorts all normalized indices non-uniformly.
#
# The true per-scene values are read from STAC metadata when available 
# (see indices.to_reflectance / downloader), and we fall back to these constants 
# only if metadata is missing.
S2_QUANTIFICATION_VALUE = 10000.0   # BOA_QUANTIFICATION_VALUE
S2_BOA_ADD_OFFSET = -1000.0         # BOA_ADD_OFFSET for baseline >= 04.00

# Numerical stabilizer for normalized-difference denominators.
EPS = 1e-6


# ---------------------------------------------------------------------------
# semantic weights (L) related ESA WorldCover class based on applicaion focus
# ---------------------------------------------------------------------------
#
# L modulates the spectral wildfire risk according to land-cover semantics.
# Convention used downstream:
#
#   L == -1.0  -> HARD EXCLUSION. The pixel can never be a hotspot.
#                 Used for classes with zero relevance to *wildland* fire
#                 (water, snow, built-up): in our civil-protection scenario
#                 drones are tasked over rural/wildland areas, so towns,
#                 lakes and glaciers must be removed definitively.
#
#   -1 < L < 0 -> SUPPRESSION. Real vegetation may exist but ignites poorly
#                 or is low priority (bare soil, wetlands). Risk is reduced.
#
#   L == 0     -> NEUTRAL. No semantic correction.
#
#   0 < L <= 1 -> AMPLIFICATION. Fuel-bearing wildland classes (forest,
#                 shrubland, grassland). Risk is boosted.
#
# Each weight below is justified by its flammability / fuel-continuity role
# in a wildland-fire context.
#
# Tuple format: class_id -> (name, L)
WORLDCOVER_LABELS = {
    # 10 Trees — forest canopy. Highest standing biomass and crown-fire
    #    potential; the prototypical wildland fuel. Maximum amplification.
    10:  ("Trees", 1.0),

    # 20 Shrubland — Mediterranean maquis/garrigue. Extremely fire-prone:
    #    dense, low, resinous, highly continuous fuel. Near-maximum.
    20:  ("Shrubland", 0.9),

    # 30 Grassland — fine, fast-drying fuel. Ignites and spreads very
    #    rapidly but carries little total energy. Moderate-high boost.
    30:  ("Grassland", 0.6),

    # 40 Cropland — managed, often irrigated/harvested; flammable only
    #    seasonally (stubble). Mild boost, well below natural vegetation.
    40:  ("Cropland", 0.3),

    # 50 Built-up — urban/industrial. Outside mission scope. HARD EXCLUSION.
    50:  ("Built-up", -1.0),

    # 60 Bare / sparse vegetation — rock, soil. Almost no fuel; acts as a
    #    natural firebreak. Strong suppression (not excluded: sparse dry
    #    grass can still carry fire at the margins).
    60:  ("Bare / sparse vegetation", -0.4),

    # 70 Snow & Ice — non-combustible. HARD EXCLUSION.
    70:  ("Snow / Ice", -1.0),

    # 80 Permanent water — non-combustible. HARD EXCLUSION.
    80:  ("Permanent water", -1.0),

    # 90 Herbaceous wetland — saturated ground, high live-fuel moisture;
    #    ignites poorly. Suppression.
    90:  ("Herbaceous wetland", -0.5),

    # 95 Mangroves — saline, water-saturated woody vegetation, low
    #    flammability. Irrelevant for Italy but kept for completeness.
    #    Mild suppression rather than the previous (wrong) positive boost.
    95:  ("Mangroves", -0.3),

    # 100 Moss & lichen — very low, sparse biomass on poor substrates.
    #     Negligible fuel. Slight suppression.
    100: ("Moss / lichen", -0.2),
}

# Threshold under which a class is treated as a HARD EXCLUSION downstream.
# (Any weight <= this value zeroes the pixel out of the ranking.)
HARD_EXCLUSION_THRESHOLD = -0.999


# ---------------------------------------------------------------------------
# Default WildFireRisk weights
# ---------------------------------------------------------------------------
#
# In the new multiplicative model these are EXPONENTS, not linear weights
# (see wildfire.wildfire_risk for the rationale). They bias the geometric
# mean toward dryness or toward fuel.
DEFAULT_DRYNESS_WEIGHT = 0.6   # w_d : emphasis on flammability (dryness)
DEFAULT_FUEL_WEIGHT = 0.4      # w_f : emphasis on available biomass (fuel)

# Default Fuel-Load mixing coefficient between NDVI and EVI.
DEFAULT_ALPHA = 0.4

# Default crop size (pixels per side of the square AOI raster).
DEFAULT_CROP_SIZE = 512
