"""
-- Wildfire risk metric --

Description:
    This module turns spectral indices + land-cover semantics into a single
    risk map in [-1, 1], where +1 = highest priority area, -1 = ignore.


-- WHY A MULTIPLICATIVE (CONJUNCTIVE) MODEL INSTEAD OF A WEIGHTED SUM --

A wildland fire requires BOTH conditions simultaneously:
    1. available fuel        (biomass that can burn)   -> F
    2. flammability/dryness  (low fuel moisture)       -> D

These conditions are conjunctive ("AND"), not compensatory ("OR").
A weighted sum  W = w_d*D + w_f*F  is compensatory: a very high value of
one term can mask the near-absence of the other. With a sum, "lots of wet
fuel" and "dry bare ground" can score the same, which is physically wrong —
neither location is dangerous, yet the sum may rate them moderate.

A multiplicative (geometric) combination is the standard way to encode an
AND relationship between normalized factors, and it mirrors how operational
fire-danger systems behave (fuel availability gates the effect of dryness:
no fuel => no fire regardless of how dry it is). We therefore use a weighted
geometric mean of the two factors after rescaling them to [0, 1]:

    R01 = (F01 ** w_f) * (D01 ** w_d)        with  w_f + w_d = 1

Properties:
    * If either factor is ~0 (no fuel, or fully moist), R01 ~ 0. The AND
      semantics hold: both are necessary.
    * The exponents w_f, w_d bias the geometric mean toward fuel or dryness
      without breaking the conjunction.
    * Monotone increasing in both factors.
Finally R01 in [0, 1] is mapped back to [-1, 1] for display consistency
with the rest of the app.
"""

import numpy as np
# project import
from src.constants import HARD_EXCLUSION_THRESHOLD


# ---------------------------------------------------------------------------
# Helpers: map signed indices in [-1, 1] to [0, 1] and back.
# ---------------------------------------------------------------------------
def _to_unit(x):
    """Map [-1, 1] -> [0, 1]. NaN preserved. Used for the final risk scale."""
    return (x + 1.0) / 2.0


def _to_signed(x):
    """Map [0, 1] -> [-1, 1]. NaN preserved."""
    return x * 2.0 - 1.0


# Informative ranges of the underlying factors. NDVI/EVI for real vegetation
# and the dryness term (-NDMI) rarely occupy the full [-1, 1]; mapping the
# theoretical full range to [0, 1] would crush the useful signal into a narrow
# high band and make the risk saturate. We anchor the [0, 1] rescaling to the
# range that actually carries information, recovering dynamic range and giving
# the geometric mean room to discriminate.
_FUEL_MIN, _FUEL_MAX = -0.2, 0.9      # typical fuel-term span over land
_DRY_MIN, _DRY_MAX = -0.6, 0.6        # typical dryness-term span


def _factor_to_unit(x, lo, hi):
    """
    Rescale a signed factor to [0, 1] using its INFORMATIVE range [lo, hi],
    clipped. Preserves NaN. 
    This avoids the dynamic-range compression of the naive (x+1)/2 mapping.
    """
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


# ------------------------------- Fuel load -------------------------------

def fuel_load(ndvi, evi, alpha=0.4):
    """
    Fuel load F = alpha*NDVI + (1 - alpha)*EVI.   Range [-1, 1].

    NOTE: the previous tanh() compression was removed. Its argument was
    already a convex combination of two values in [-1, 1], so it was already
    bounded; tanh only squeezed the dynamic range toward 0 and DESTROYED
    contrast — exactly what we need to preserve to discriminate hotspots.
    We keep F linear and bounded.

    NDVI contributes greenness/biomass; EVI is added because it saturates
    less over dense canopy, so high-biomass forests remain separable.
    """
    fuel = alpha * ndvi + (1.0 - alpha) * evi
    return np.clip(fuel, -1.0, 1.0)


# ------------------------------- Dryness -------------------------------

def dryness(ndmi):
    """
    Dryness D = -NDMI.   Range [-1, 1].  High D => dry vegetation.

    CAVEAT (documented limitation, mitigated by the multiplicative model):
    NDMI is defined on vegetation water content. Over bare soil/rock NDMI is
    low simply because vegetation is absent, which would inflate D. In the
    multiplicative risk this is harmless: such pixels have ~0 fuel, so the
    product collapses to ~0 regardless of D. The semantic layer (bare-soil
    suppression) removes any residual.
    """
    return -ndmi


# -------------------- Base wildfire risk (conjunctive) --------------------
def wildfire_risk(D, F, wd=0.6, wf=0.4):
    """
    Conjunctive base risk via a weighted geometric mean.

    Steps:
        1. Rescale F, D from [-1, 1] to [0, 1].
        2. Weighted geometric mean: R01 = F01**wf * D01**wd.
        3. Rescale back to [-1, 1].

    Args:
        D, F : np.ndarray   in [-1, 1] (NaN allowed for masked pixels)
        wd, wf : float      exponents, should satisfy wd + wf = 1.

    Returns:
        np.ndarray in [-1, 1]; NaN preserved on masked pixels.
    """
    # Rescale each factor to [0, 1] using its informative range (not the
    # naive (x+1)/2, which compresses the useful signal and causes saturation).
    F01 = _factor_to_unit(F, _FUEL_MIN, _FUEL_MAX)
    D01 = _factor_to_unit(D, _DRY_MIN, _DRY_MAX)

    # Clip strictly into [0, 1] before the power (guards round-off). NaN stays.
    F01 = np.clip(F01, 0.0, 1.0)
    D01 = np.clip(D01, 0.0, 1.0)

    # Weighted geometric mean. With wf + wd = 1 this is a true weighted
    # geometric mean and stays in [0, 1].
    R01 = (F01 ** wf) * (D01 ** wd)

    return np.clip(_to_signed(R01), -1.0, 1.0)


# -------------------- Advanced wildfire risk (conjunctive) --------------------

def advanced_wildfire_risk(W, L, amp_gain=0.5):
    """
    Apply land-cover semantics correction to the base risk W using 
    multiplier L in [-1, 1] (see constants.WORLDCOVER_LABELS).

    Anti-saturation:
    The amplification branch uses (1 + amp_gain * L) for L > 0 instead of the
    full (1 + L). With the full factor, forest (L = 1) doubled the unit-scale
    risk and pushed almost every vegetated pixel to the +1 ceiling, so the
    advanced map became a near-uniform field of "maximum interest" and the
    top-N hotspots were just the first members of one huge saturated set.
    A gentler gain (default 0.5) keeps forests prioritized while preserving
    the internal contrast that lets genuine hotspots stand out.

    SIGN BUG FIX:
    The old version multiplied the SIGNED risk W directly by (1 + L). When
    W < 0 (e.g. a forest pixel that happens to score low), multiplying by a
    factor > 1 pushed it MORE negative — i.e. "boosting" a forest actually
    made it look more like an ignore-area. The fix is to apply the semantic
    gain on the UNIT-SCALE risk in [0, 1], where amplification and
    suppression behave monotonically regardless of the original sign.

    Steps:
        1. W (signed, [-1,1]) -> w01 in [0, 1].
        2. Hard exclusions (L <= -0.999): force result to 0 (=> -1 signed).
           Water / snow / built-up can never be hotspots in this scenario.
        3. Suppression (-1 < L < 0):    w01 *= (1 + L)   in (0, 1)  -> lowers.
        4. Amplification (0 < L <= 1):  w01 *= (1 + L)   in (1, 2]  -> raises.
        5. Clip to [0, 1], map back to [-1, 1].

    Args:
        W : np.ndarray   base risk in [-1, 1] (NaN allowed)
        L : np.ndarray   semantic multiplier in [-1, 1]

    Returns
        np.ndarray in [-1, 1]; NaN preserved.
    """
    # Work on the unit-scale, sign-free risk.
    w01 = _to_unit(W)

    # 2) Hard exclusions: definitively remove out-of-scope land cover.
    hard = L <= HARD_EXCLUSION_THRESHOLD

    # 3) Suppression (L < 0): multiply by (1 + L) in (0, 1) -> lowers risk.
    # 4) Amplification (L > 0): interpolate TOWARD the ceiling instead of
    #    multiplying. Multiplying by (1 + amp*L) pushed the whole upper half
    #    past 1 and clipped it into one saturated plateau. The interpolation
    #        w01 + amp*L*(1 - w01)
    #    raises each pixel by a fraction of its remaining headroom, so it is
    #    monotone, never exceeds 1, and PRESERVES the internal ordering (a
    #    pixel that was higher stays higher), keeping hotspots discriminable.
    L_pos = np.clip(L, 0.0, None)
    L_neg = np.clip(L, None, 0.0)

    suppressed = w01 * (1.0 + L_neg)                  # active where L<0
    amplified = w01 + amp_gain * L_pos * (1.0 - w01)  # active where L>0

    # Combine: where L>0 use amplified, where L<0 use suppressed, else w01.
    w01 = np.where(L > 0.0, amplified, suppressed)
    w01 = np.where(hard, 0.0, w01)  # excluded pixels -> 0

    # Force exclusions exactly to 0 even if w01 was NaN there, so they never
    # win the ranking. (NaN * 0 would stay NaN otherwise.)
    w01 = np.where(hard, 0.0, w01)

    w01 = np.clip(w01, 0.0, 1.0)
    return np.clip(_to_signed(w01), -1.0, 1.0)


def percentile_stretch(risk_map, low_pct=2.0, high_pct=99.8):
    """
    Relative contrast stretch of a risk map onto the full [-1, 1] range.

    Motivation:
    When most of the AOI is e.g. dense forest, the absolute risk piles up
    near the ceiling and the map looks uniformly maximal, hiding the internal
    structure that distinguishes one stand from another. A percentile stretch
    remaps the [low_pct, high_pct] value range to [-1, 1], so RELATIVE maxima
    become visible and the hotspot ranking discriminates within the dominant
    land cover.

    IMPORTANT: this changes the ABSOLUTE meaning of the values (it is a
    relative, per-scene normalization). Use it for relative prioritization,
    not for fixed-threshold decisions. Hard-excluded pixels (NaN or the floor)
    are preserved at the floor. NaN is preserved.

    Args:
        risk_map : np.ndarray in [-1, 1] with NaN allowed.
        low_pct, high_pct : percentiles defining the stretch window.

    Returns:
        np.ndarray in [-1, 1].
    """
    out = risk_map.copy()
    valid = out[~np.isnan(out)]
    if valid.size == 0:
        return out

    lo = np.percentile(valid, low_pct)
    hi = np.percentile(valid, high_pct)
    if hi - lo < 1e-9:
        return out  # degenerate (constant map); nothing to stretch

    # Linear remap [lo, hi] -> [-1, 1], clipped.
    stretched = (out - lo) / (hi - lo)          # -> [0, 1] within window
    stretched = np.clip(stretched, 0.0, 1.0)
    return _to_signed(stretched)
