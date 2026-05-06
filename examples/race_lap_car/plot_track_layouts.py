"""
Track Layout Figures
====================
Produces one figure per track showing:
  - filled track surface (grey)
  - left and right boundary lines
  - smoothed centerline (coloured by curvature magnitude)
  - track-width annotation

Run:
    python plot_track_layouts.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from pathlib import Path

# Add parent dir so we can import tracks.py directly
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracks import berlin_2018

# Use the same Monza GeoJSON track loader as race_double_track, but avoid the
# local `tracks.py` shadowing that module name.
import importlib.util

_DT_TRACKS_PATH = Path(__file__).resolve().parents[1] / "race_double_track" / "tracks.py"
_spec = importlib.util.spec_from_file_location("double_track_tracks", _DT_TRACKS_PATH)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Could not load race_double_track tracks.py from {_DT_TRACKS_PATH}")
double_track_tracks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(double_track_tracks)
monza_geojson = double_track_tracks.monza

NUM_NODES = 301
S_SMOOTH = 0.1


def build_boundary(x_c, y_c, s_c, w_right, w_left):
    """Return (x_left, y_left, x_right, y_right) boundary arrays."""
    dx = np.gradient(x_c, s_c)
    dy = np.gradient(y_c, s_c)
    mag = np.hypot(dx, dy)
    mag = np.where(mag < 1e-12, 1e-12, mag)
    # unit normal pointing left of travel direction
    nx, ny = -dy / mag, dx / mag
    x_left  = x_c + w_left  * nx
    y_left  = y_c + w_left  * ny
    x_right = x_c - w_right * nx
    y_right = y_c - w_right * ny
    return x_left, y_left, x_right, y_right


def plot_track_layout(track, ax, title=None):
    """Draw track layout on *ax*."""
    x_c = track.x
    y_c = track.y
    s_c = track.s
    kappa = track.kappa

    x_left, y_left, x_right, y_right = build_boundary(
        x_c, y_c, s_c, track.w_right, track.w_left
    )

    # --- filled track surface ---
    poly_x = np.concatenate([x_left, x_right[::-1]])
    poly_y = np.concatenate([y_left, y_right[::-1]])
    ax.fill(poly_x, poly_y, color="#d9d9d9", zorder=0, label="_nolegend_")

    # --- boundary lines ---
    ax.plot(x_left,  y_left,  color="#333333", lw=1.2, zorder=2, label="Boundary")
    ax.plot(x_right, y_right, color="#333333", lw=1.2, zorder=2)

    # --- centerline coloured by |κ| ---
    pts  = np.column_stack([x_c, y_c]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    kappa_abs = np.abs(kappa)
    lc = LineCollection(
        segs,
        cmap="plasma",
        norm=Normalize(0, kappa_abs.max()),
        lw=2.0,
        zorder=3,
    )
    lc.set_array(0.5 * (kappa_abs[:-1] + kappa_abs[1:]))
    ax.add_collection(lc)
    cb = plt.colorbar(lc, ax=ax, shrink=0.65, pad=0.02)
    cb.set_label("|κ| (1/m)", fontsize=9)

    # --- track-width annotation (sample a few locations) ---
    n_ann = 6
    idx_ann = np.linspace(0, len(x_c) - 1, n_ann, dtype=int)
    for i in idx_ann:
        ax.annotate(
            "",
            xy=(x_right[i], y_right[i]),
            xytext=(x_left[i], y_left[i]),
            arrowprops=dict(arrowstyle="<->", color="#1a6faf", lw=0.8),
            zorder=4,
        )

    # --- labels ---
    w_mean = (track.w_right + track.w_left).mean()
    ax.set_title(
        f"{title or track.name}  |  L = {track.s_total:.0f} m  |  "
        f"mean width = {w_mean:.1f} m",
        fontsize=10,
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.grid(True, alpha=0.2)

    # legend proxy
    center_patch = mpatches.Patch(color="none", label="Centerline (colour = |κ|)")
    bound_line   = plt.Line2D([0], [0], color="#333333", lw=1.2, label="Track boundary")
    width_arrow  = plt.Line2D([0], [0], color="#1a6faf", lw=0.8, label="Track width sample")
    ax.legend(handles=[center_patch, bound_line, width_arrow],
              fontsize=8, loc="upper right")


# ── Berlin ──────────────────────────────────────────────────────────────────
berlin = berlin_2018(NUM_NODES, s_smooth=S_SMOOTH)
fig_b, ax_b = plt.subplots(figsize=(10, 9))
plot_track_layout(berlin, ax_b, title="Berlin 2018 Formula E — Track Layout")
fig_b.tight_layout()
fig_b.savefig("track_layout_berlin.png", dpi=150)
print("Saved track_layout_berlin.png")

# ── Monza (GeoJSON it-1922) ─────────────────────────────────────────────────
monza = monza_geojson(NUM_NODES, s_smooth=S_SMOOTH, half_width=6.0)
fig_m, ax_m = plt.subplots(figsize=(10, 9))
plot_track_layout(monza, ax_m, title="Monza (GeoJSON it-1922) — Track Layout")
fig_m.tight_layout()
fig_m.savefig("track_layout_monza.png", dpi=150)
print("Saved track_layout_monza.png")

print("Done.")
