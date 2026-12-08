"""
Visualization utilities (matplotlib figures for Streamlit).

Each function builds and returns a matplotlib Figure (it does NOT call
plt.show()), so the caller can hand it straight to Streamlit via st.pyplot().
Covers: single-band risk/index maps, the categorical WorldCover map, the
true-color RGB preview, the ranked-points overlay, the cloud-mask preview and
the risk-distribution histogram.
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
# project import
from src.constants import WORLDCOVER_LABELS


def show_map(data, title, cmap="RdYlGn", vmin=-1, vmax=1):
    """
    Render a generic single-band 2D map with a colorbar.

    Used for the continuous layers (NDVI, dryness, fuel, base/advanced risk).
    The color scale is fixed to [vmin, vmax] so maps are visually comparable
    across runs. NaN pixels (invalid / masked) are left unpainted and render
    transparent.

    Args:
        data (np.ndarray): 2D array to display.
        title (str): figure title.
        cmap (str): matplotlib colormap name (default "RdYlGn").
        vmin, vmax (float): fixed lower/upper bounds of the color scale
            (default -1 / +1, matching the index and risk ranges).

    Returns:
        matplotlib.figure.Figure: the rendered figure.
    """
    
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    plt.colorbar(im, ax=ax)
    return fig


def show_worldcover(labels):
    """
    Render the WorldCover land-cover map as a discrete, color-coded image with
    a named legend.

    WorldCover class codes are not contiguous (10, 20, 30, ... 100), so they
    are first remapped to contiguous indices (0, 1, 2, ...) matching the order
    of WORLDCOVER_LABELS. A fixed categorical palette is then applied, one
    color per class, and the colorbar ticks are relabeled with the human class
    names (from constants) rather than numeric codes.

    Args:
        labels (np.ndarray): 2D array of WorldCover class codes.

    Returns:
        matplotlib.figure.Figure: the rendered figure.

    Note:
        The palette must have at least as many colors as there are classes and
        is assumed aligned to the WORLDCOVER_LABELS order. Pixels whose code is
        not in WORLDCOVER_LABELS keep index 0 (they are not remapped), so they
        take the first class's color — consistent with nodata being mapped to 0
        upstream.
    """
    
    classes = list(WORLDCOVER_LABELS.keys())
    names = [WORLDCOVER_LABELS[c][0] for c in classes]

    # Fixed, readable palette aligned to the class order above.
    colors = [
        "darkgreen", "olive", "limegreen", "yellowgreen", "red",
        "tan", "lightcyan", "blue", "cyan", "seagreen", "gray",
    ]
    cmap = mcolors.ListedColormap(colors[: len(classes)])

    mapping = {c: i for i, c in enumerate(classes)}
    plot_data = np.zeros_like(labels, dtype=np.int32)
    for cls, idx in mapping.items():
        plot_data[labels == cls] = idx

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(plot_data, cmap=cmap, vmin=0, vmax=len(classes) - 1)
    ax.set_title("WorldCover Classes")
    cbar = plt.colorbar(im, ax=ax, ticks=range(len(classes)))
    cbar.ax.set_yticklabels(names)
    return fig


def create_rgb_image(red, green, blue, gain=2.5):
    """
    Build a natural-color (true-color) RGB preview from the R/G/B bands.

    The input bands are in physical REFLECTANCE (0..~0.4 typical), not raw
    Digital Numbers. A fixed divisor (the old "/3000", tuned for DN 0..10000)
    would map reflectance values to near-zero and render the whole image black.

    To be robust to the absolute scale (reflectance vs DN) and to scene
    brightness, the image is normalized by the 98th percentile of the VALID
    pixels (its "white point") rather than a hard-coded divisor, then a small
    gain is applied and the result is clipped to [0, 1]. Using the 98th
    percentile (instead of the max) avoids a few bright outliers washing the
    whole image out. NaN pixels (uncovered / cloud-masked) are rendered black
    so those areas are visually obvious.

    Args:
        red, green, blue (np.ndarray): 2D reflectance bands (B04, B03, B02),
            same shape, possibly containing NaN.
        gain (float): brightness gain; the term (gain / 2.5) means the default
            2.5 is neutral (factor 1.0), higher brightens, lower darkens.

    Returns:
        np.ndarray: an (H, W, 3) float array in [0, 1], ready for imshow.
    """
    
    stack = np.dstack([red, green, blue]).astype(np.float32)

    valid = stack[np.isfinite(stack)]
    if valid.size:
        # 98th percentile of valid reflectance -> white point.
        p98 = np.percentile(valid, 98)
        scale = p98 if p98 > 1e-6 else 1.0
    else:
        scale = 1.0

    rgb = np.clip(stack / scale * (gain / 2.5), 0.0, 1.0)
    rgb = np.nan_to_num(rgb, nan=0.0)  # masked / uncovered -> black
    return rgb


def _annotate_points(ax, points, color, prefix):
    """
    Overlay numbered rank markers (prefix + 1, 2, 3, ...) on an axis.

    Draws a hollow circle at each point and writes its rank inside, so the
    ranking is unambiguous on the map (clearer than anonymous identical
    crosses). Points are assumed already ordered best-first (rank follows list
    order).

    Args:
        ax (matplotlib.axes.Axes): axis to draw on (in pixel coordinates).
        points (list[dict]): points as {"x", "y", ...}, in ranking order.
        color (str): marker and label color.
        prefix (str): short tag prepended to the rank, e.g. "H" for hotspot,
            "C" for coldspot (-> "H1", "H2", ... / "C1", "C2", ...).

    Returns:
        None. Draws onto `ax` in place.
    """
    
    for rank, p in enumerate(points, start=1):
        ax.scatter(
            p["x"], p["y"],
            s=140, facecolors="none", edgecolors=color, linewidths=1.8,
        )
        ax.annotate(
            f"{prefix}{rank}",
            (p["x"], p["y"]),
            color=color,
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="center",
        )


def show_rgb_with_points(rgb, hotspots, coldspots=None):
    """
    Show the RGB image with the ranked points overlaid.

    Hotspots are drawn in red and labeled H1..Hn; coldspots, if given, in blue
    and labeled C1..Cn. This is the main visual summary the operator reads.

    Args:
        rgb (np.ndarray): (H, W, 3) image from create_rgb_image.
        hotspots (list[dict]): ranked hotspot points {"x", "y", ...}.
        coldspots (list[dict] | None): ranked coldspot points, or None to omit.

    Returns:
        matplotlib.figure.Figure: the rendered figure.
    """
    
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb)
    _annotate_points(ax, hotspots, color="red", prefix="H")
    if coldspots:
        _annotate_points(ax, coldspots, color="deepskyblue", prefix="C")
    ax.set_title("RGB + Ranked Hotspots (H) / Coldspots (C)")
    return fig


def show_rgb_with_hotspots(rgb, hotspots):
    """Deprecated alias of show_rgb_with_points (hotspots only)."""
    return show_rgb_with_points(rgb, hotspots)


def show_mask(mask):
    """
    Render a boolean cloud/validity mask as a grayscale image.

    Args:
        mask (np.ndarray): 2D boolean (or 0/1) array; True/1 = valid, shown
            white, False/0 = masked, shown black.

    Returns:
        matplotlib.figure.Figure: the rendered figure.
    """
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(mask, cmap="gray")
    ax.set_title("Cloud Mask")
    return fig


def show_distribution(dist, title="Advanced risk distribution"):
    """
    Render the risk-value distribution as a bar chart (percentage per bin).

    Lets the user see at a glance how the risk values are spread, and in
    particular how much of the map sits at the extremes: a tall bar at +1 means
    the top-N points are drawn from a large saturated plateau (so the ranking
    within it is somewhat arbitrary) — the same insight the tie counts give
    numerically.

    Args:
        dist (dict): output of stats.distribution, with:
            "bin_edges" (list[float]): the N+1 bin edges across [-1, 1];
            "percent" (list[float]): the N per-bin percentages of valid pixels.

    Returns:
        matplotlib.figure.Figure: the rendered figure.
    """
    
    edges = dist["bin_edges"]
    pct = dist["percent"]
    centers = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(pct))]
    width = (edges[1] - edges[0]) * 0.9

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(centers, pct, width=width, color="#c0392b", edgecolor="black",
           linewidth=0.3)
    ax.set_xlabel("Advanced WildFireRisk value")
    ax.set_ylabel("% of valid pixels")
    ax.set_title(title)
    ax.set_xlim(-1.0, 1.0)
    return fig
