import numpy as np
import matplotlib.pyplot as plt
from typing import Iterable, Tuple, Optional, Dict
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm

def compute_offsets(x_gps, y_gps, x_lidar, y_lidar):
    x_gps = np.asarray(x_gps, dtype=float)
    y_gps = np.asarray(y_gps, dtype=float)
    x_lidar = np.asarray(x_lidar, dtype=float)
    y_lidar = np.asarray(y_lidar, dtype=float)
    dx = x_lidar - x_gps
    dy = y_lidar - y_gps
    dist = np.hypot(dx, dy)
    bearing_deg = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    return dx, dy, dist, bearing_deg

def ecdf_arrays(values):
    x_sorted = np.sort(np.asarray(values, dtype=float))
    y_ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
    return x_sorted, y_ecdf

def plot_ecdf(values, ax=None, quantiles=(0.5, 0.68, 0.95), show_mean=True,
              xlabel='Horizontal error distance (m)', ylabel='Cumulative fraction',
              title='ECDF of horizontal error', annotate=True):
    x_sorted, y_ecdf = ecdf_arrays(values)
    vals = np.asarray(values, dtype=float)
    mean_v = float(np.mean(vals))
    stats = {'mean': mean_v, 'median': float(np.quantile(vals, 0.5))}
    for q in quantiles:
        stats[f'q{int(round(q*100))}'] = float(np.quantile(vals, q))
    created_fig = False
    if ax is None:
        plt.figure(figsize=(8, 5))
        ax = plt.gca()
        created_fig = True
    ax.plot(x_sorted, y_ecdf, linewidth=2)
    labels = []
    if show_mean:
        ax.axvline(mean_v, linestyle='--')
        labels.append(f'mean = {mean_v:.1f} m')
    for q in quantiles:
        qv = stats[f'q{int(round(q*100))}']
        ax.axvline(qv, linestyle=':')
        labels.append(f'{int(round(q*100))}% = {qv:.1f} m')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if annotate:
        ax.legend(labels)
    if created_fig:
        plt.tight_layout()
    return stats

def bearings_from_deltas(dx, dy):
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    return (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0

def plot_error_rose(bearing_deg, bins=24, ax=None, weights=None,
                    title='Error-rose: bearing of handheld → LiDAR'):
    theta = np.radians(np.asarray(bearing_deg, dtype=float))
    w = None if weights is None else np.asarray(weights, dtype=float)
    created_ax = False
    if ax is None:
        plt.figure(figsize=(7, 7))
        ax = plt.subplot(111, polar=True)
        created_ax = True
    counts, bin_edges = np.histogram(theta, bins=bins, weights=w, range=(0, 2*np.pi))
    ax.hist(theta, bins=bins, weights=w)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_title(title)
    if created_ax:
        plt.tight_layout()
    return counts, np.degrees(bin_edges)

def plot_error_rose_from_deltas(dx, dy, bins=24, ax=None, weight_by_magnitude=False,
                                title='Error-rose: bearing of handheld → LiDAR'):
    dx = np.asarray(dx, dtype=float)
    dy = np.asarray(dy, dtype=float)
    bearing_deg = bearings_from_deltas(dx, dy)
    weights = np.hypot(dx, dy) if weight_by_magnitude else None
    return plot_error_rose(bearing_deg, bins=bins, ax=ax, weights=weights, title=title)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

def _pastel_purple_cmap():
    # Light -> fuller purple gradient
    return LinearSegmentedColormap.from_list(
        "pastel_purple",
        ["#F6F0FA", "#EADAF7", "#D8BFF0", "#C7A4EA", "#B388FF", "#9C6BDE", "#7E57C2", "#6A1B9A"]
    )

def plot_error_rose_colored(
    bearing_deg,
    distances,
    bins=24,
    height_mode="count",   # "count" | "weighted" | "density"
    color_stat="mean",     # "mean" | "median" | "p90"
    vmin=0.0,
    vmax=None,             # default: 95th percentile of distances
    gamma=0.8,             # <1 makes low values lighter, highs fuller
    show_colorbar=True,
    title="Error-rose: colored by distance (0°=N, clockwise)",
):
    """
    Polar histogram where bar height = frequency (or weighted),
    and bar color = distance statistic per direction bin.
    0° = North, increasing clockwise.
    """
    cmap = _pastel_purple_cmap()
    theta = np.radians(np.asarray(bearing_deg, dtype=float) % 360.0)
    dist  = np.asarray(distances, dtype=float)

    # Bin edges/centers
    edges = np.linspace(0, 2*np.pi, bins + 1, endpoint=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(theta, edges) - 1
    idx[idx == bins] = 0

    N = len(dist)
    heights = np.zeros(bins, float)
    color_vals = np.full(bins, np.nan, float)

    for k in range(bins):
        m = (idx == k)
        if not np.any(m):
            continue
        if height_mode == "count":
            heights[k] = m.sum()
        elif height_mode == "weighted":
            heights[k] = dist[m].sum()
        elif height_mode == "density":
            heights[k] = m.sum() / N
        else:
            raise ValueError("height_mode must be 'count', 'weighted', or 'density'")

        if color_stat == "mean":
            color_vals[k] = float(np.mean(dist[m]))
        elif color_stat == "median":
            color_vals[k] = float(np.median(dist[m]))
        elif color_stat == "p90":
            color_vals[k] = float(np.percentile(dist[m], 90))
        else:
            raise ValueError("color_stat must be 'mean', 'median', or 'p90'")

    if vmax is None:
        vmax = float(np.percentile(dist, 95))
    norm = PowerNorm(gamma=gamma, vmin=float(vmin), vmax=float(vmax), clip=True)

    # Map colors (empty bins -> very light)
    colors = []
    very_light = cmap(0.02)
    for val in color_vals:
        colors.append(very_light if np.isnan(val) else cmap(norm(val)))

    fig = plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, polar=True)
    width = (2*np.pi) / bins
    ax.bar(centers, heights, width=width, align="center", color=colors, edgecolor="none")

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title(title)

    if show_colorbar:
        import matplotlib as mpl
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.10, fraction=0.05)
        cbar.set_label("Distance (m)")

    plt.tight_layout()
    return ax


def rose_distance_height_count_color(
    bearing_deg,
    distances,
    bins: int = 24,
    stat: str = "median",          # "median" or "mean" for bar height
    gamma: float = 0.8,            # color easing for counts (lower -> lighter lows)
    vmax_count: float | None = None,  # fix color scale across plots (default: max count)
    show_colorbar: bool = True,
    title: str = "Error-rose: height = distance; color = count (0°=N, clockwise)",
):
    """
    Polar rose where:
      - bar HEIGHT = per-bin distance statistic (median/mean) in meters
      - bar COLOR  = per-bin COUNT (light pastel = few, fuller purple = many)

    Parameters
    ----------
    bearing_deg : array-like
        Bearings (degrees). 0° = North, increasing clockwise.
    distances : array-like
        Horizontal error magnitudes (meters).
    bins : int
        Number of angular bins (e.g., 24 -> 15° bins).
    stat : {"median", "mean"}
        Statistic used for bar height per bin.
    gamma : float
        Power normalization exponent for count->color mapping.
    vmax_count : float or None
        Max for count color normalization. Use None to auto (max count).
        Set a fixed value to keep colors comparable across figures.
    show_colorbar : bool
        Show a colorbar labeled "Count".
    title : str
        Plot title.

    Returns
    -------
    ax : matplotlib.axes._subplots.PolarAxesSubplot
    out : dict with arrays: counts, heights_m, bin_edges_deg, bin_centers_deg
    """
    theta = np.radians(np.asarray(bearing_deg, dtype=float) % 360.0)
    dist  = np.asarray(distances, dtype=float)

    # Bin edges & centers
    edges = np.linspace(0, 2*np.pi, bins + 1, endpoint=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(theta, edges) - 1
    idx[idx == bins] = 0  # wrap

    counts = np.zeros(bins, dtype=float)
    heights = np.zeros(bins, dtype=float)

    # Per-bin stats
    for k in range(bins):
        mask = (idx == k)
        counts[k] = mask.sum()
        if counts[k] > 0:
            if stat == "median":
                heights[k] = float(np.median(dist[mask]))
            elif stat == "mean":
                heights[k] = float(np.mean(dist[mask]))
            else:
                raise ValueError("stat must be 'median' or 'mean'")
        else:
            heights[k] = 0.0

    # Color mapping from counts
    cmap = _pastel_purple_cmap()
    if vmax_count is None:
        vmax_count = counts.max() if counts.max() > 0 else 1.0
    norm = PowerNorm(gamma=gamma, vmin=0.0, vmax=float(vmax_count), clip=True)
    very_light = cmap(0.02)
    colors = [very_light if c == 0 else cmap(norm(c)) for c in counts]

    # Plot
    fig = plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, polar=True)
    width = (2*np.pi) / bins
    ax.bar(centers, heights, width=width, align="center", color=colors, edgecolor="none")

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title(title)

    # Radial ticks in meters (based on height range)
    if np.nanmax(heights) > 0:
        max_h = float(np.nanmax(heights))
        # choose pleasant ticks up to max_h
        candidates = np.array([2,5,10,15,20,25,30,40,50])
        ax.set_rticks([t for t in candidates if t <= max_h * 1.05])
        ax.set_rlabel_position(135)

    if show_colorbar:
        import matplotlib as mpl
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.10, fraction=0.05)
        cbar.set_label("Count")

    plt.tight_layout()
    out = {
        "counts": counts,
        "heights_m": heights,
        "bin_edges_deg": np.degrees(edges),
        "bin_centers_deg": np.degrees(centers),
    }
    return ax, out

