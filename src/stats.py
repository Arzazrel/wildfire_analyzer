"""
Risk-map statistics and diagnostics.

Two purposes:

1. Saturation / distribution diagnostics
   Tell the user how the advanced-risk values are distributed, so they can
   see when a large fraction of the map sits at the extremes. If 50% of the
   map is at +1, the "top 10 hotspots" are NOT meaningfully the 10 best — they
   are merely the first 10 picked from a huge equally-ranked set. Making this
   explicit prevents over-interpreting the ranking.

2. Tie counting
   For each extracted point, report how many pixels in the whole map share
   (approximately) that value, i.e. the size of the equal-rank set it was
   drawn from.
"""

import numpy as np


def distribution(risk_map, bins=20):
    """
    Histogram of valid (non-NaN) risk values over [-1, 1].

    Returns:
        dict:
            "bin_edges" : list of bin edges
            "counts"    : list of counts per bin
            "percent"   : list of percentage per bin
            "valid"     : number of valid pixels
    """
    valid = risk_map[~np.isnan(risk_map)]
    n = valid.size
    counts, edges = np.histogram(valid, bins=bins, range=(-1.0, 1.0))
    percent = (counts / n * 100.0) if n else counts * 0.0
    return {
        "bin_edges": [float(e) for e in edges],
        "counts": [int(c) for c in counts],
        "percent": [float(round(p, 2)) for p in percent],
        "valid": int(n),
    }


def saturation_report(risk_map, hi=0.99, lo=-0.99):
    """
    Fraction of valid pixels at/near the high and low ceilings.

    Returns:
        dict with absolute counts and percentages for:
            pixels >= hi, pixels <= lo, total valid.
    """
    valid = risk_map[~np.isnan(risk_map)]
    n = valid.size
    n_hi = int(np.sum(valid >= hi))
    n_lo = int(np.sum(valid <= lo))
    return {
        "valid": int(n),
        "high_count": n_hi,
        "high_pct": float(round(n_hi / n * 100.0, 2)) if n else 0.0,
        "low_count": n_lo,
        "low_pct": float(round(n_lo / n * 100.0, 2)) if n else 0.0,
    }


def tie_counts(risk_map, points, tol=1e-3):
    """
    For each point, count how many valid pixels share its value within tol.

    This reveals the size of the equal-rank plateau each point was drawn
    from. A large count means the point is one of many equivalents, not a
    unique optimum.

    Returns:
        list of int, same order as `points`.
    """
    valid = risk_map[~np.isnan(risk_map)]
    out = []
    for p in points:
        v = p["risk"]
        out.append(int(np.sum(np.abs(valid - v) <= tol)))
    return out
