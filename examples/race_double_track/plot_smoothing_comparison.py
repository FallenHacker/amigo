"""
Curvature smoothing comparison figure for the report.
Berlin: matches test_smoothing.py exactly (same gaussian_curvature + spline_curvature).
Monza:  uses the updated periodic spline loader with s_smooth=5.0 (final value used).
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import splprep, splev
import json

TRACKS_DIR = Path(__file__).resolve().parent / "tracks"
OUT_DIR    = Path(__file__).resolve().parent.parent / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Berlin helpers — copied verbatim from race_lap_car/test_smoothing.py
# ---------------------------------------------------------------------------
def gaussian_curvature_berlin(csv_path, num_nodes=301, smooth_sigma=3.0):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]

    n_wrap = min(5, len(x_raw))
    x_closed = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_closed = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx = np.diff(x_closed); dy = np.diff(y_closed)
    s_closed = np.concatenate([[0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    s_total  = s_closed[len(x_raw)]
    s_raw    = s_closed[:len(x_raw)]

    dxds   = np.gradient(x_closed, s_closed)
    dyds   = np.gradient(y_closed, s_closed)
    d2xds2 = np.gradient(dxds, s_closed)
    d2yds2 = np.gradient(dyds, s_closed)
    denom  = (dxds**2 + dyds**2)**1.5
    kappa_raw = ((dxds * d2yds2 - dyds * d2xds2) / denom)[:len(x_raw)]

    ds_avg     = s_total / len(s_raw)
    sigma_pts  = max(1, int(smooth_sigma / ds_avg))
    kernel_size = 6 * sigma_pts + 1
    kernel_x   = np.arange(kernel_size) - kernel_size // 2
    kernel     = np.exp(-0.5 * (kernel_x / sigma_pts)**2)
    kernel    /= kernel.sum()
    pad        = kernel_size
    kappa_padded = np.concatenate([kappa_raw[-pad:], kappa_raw, kappa_raw[:pad]])
    kappa_smooth = np.convolve(kappa_padded, kernel, mode="same")[pad:-pad]

    s_nodes = np.linspace(0, s_total, num_nodes)
    return s_nodes, np.interp(s_nodes, s_raw, kappa_smooth), s_raw, kappa_raw


def spline_curvature_berlin(csv_path, num_nodes=301, s_smooth=0.1):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]

    dx_raw = np.diff(x_raw); dy_raw = np.diff(y_raw)
    s_raw  = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_raw**2 + dy_raw**2))])

    n_wrap   = min(5, len(x_raw))
    x_closed = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_closed = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx_c = np.diff(x_closed); dy_c = np.diff(y_closed)
    s_closed = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])
    s_total  = s_closed[len(x_raw)]

    u_param = s_closed / s_closed[-1]
    tck, _  = splprep([x_closed, y_closed], u=u_param, s=s_smooth, k=5, per=True)

    n_fine  = max(10 * len(x_raw), 5000)
    u_fine  = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    dxy     = splev(u_fine, tck, der=1)
    ddxy    = splev(u_fine, tck, der=2)
    dx_f, dy_f   = np.asarray(dxy[0]),  np.asarray(dxy[1])
    ddx_f, ddy_f = np.asarray(ddxy[0]), np.asarray(ddxy[1])

    speed_f = np.sqrt(dx_f**2 + dy_f**2)
    du      = u_fine[1] - u_fine[0]
    s_fine  = np.concatenate([[0.0], np.cumsum(0.5*(speed_f[:-1]+speed_f[1:])*du)])
    kappa_fine = (dx_f * ddy_f - dy_f * ddx_f) / speed_f**3

    s_nodes = np.linspace(0.0, s_fine[-1], num_nodes)
    return s_nodes, np.interp(s_nodes, s_fine, kappa_fine)


# ---------------------------------------------------------------------------
# Monza helpers — uses updated periodic spline (tracks.py load_geojson style)
# ---------------------------------------------------------------------------
def load_monza_coords():
    with open(TRACKS_DIR / "it-1922.geojson") as f:
        data = json.load(f)
    coords = None
    for feat in data["features"]:
        geom = feat["geometry"]
        if geom["type"] == "LineString":
            coords = geom["coordinates"]; break
        elif geom["type"] == "MultiLineString":
            coords = []
            for seg in geom["coordinates"]: coords.extend(seg)
            break
    lons = np.array([c[0] for c in coords])
    lats = np.array([c[1] for c in coords])
    lat0, lon0 = np.mean(lats), np.mean(lons)
    R = 6371000.0
    x_raw = np.radians(lons - lon0) * R * np.cos(np.radians(lat0))
    y_raw = np.radians(lats - lat0) * R
    if np.hypot(x_raw[-1]-x_raw[0], y_raw[-1]-y_raw[0]) > 1.0:
        x_raw = np.append(x_raw, x_raw[0])
        y_raw = np.append(y_raw, y_raw[0])
    return x_raw, y_raw


def gaussian_curvature_monza(x_raw, y_raw, num_nodes=301, smooth_sigma=3.0):
    dx = np.diff(x_raw); dy = np.diff(y_raw)
    s_raw = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2+dy**2))])
    s_total = s_raw[-1]

    dxds   = np.gradient(x_raw, s_raw)
    dyds   = np.gradient(y_raw, s_raw)
    d2xds2 = np.gradient(dxds, s_raw)
    d2yds2 = np.gradient(dyds, s_raw)
    denom  = (dxds**2 + dyds**2)**1.5
    kappa_raw = (dxds * d2yds2 - dyds * d2xds2) / denom

    ds_avg    = s_total / len(s_raw)
    sigma_pts = max(1, int(smooth_sigma / ds_avg))
    kernel_size = 6 * sigma_pts + 1
    kernel_x  = np.arange(kernel_size) - kernel_size // 2
    kernel    = np.exp(-0.5*(kernel_x/sigma_pts)**2); kernel /= kernel.sum()
    pad       = kernel_size
    kappa_padded = np.concatenate([kappa_raw[-pad:], kappa_raw, kappa_raw[:pad]])
    kappa_smooth = np.convolve(kappa_padded, kernel, mode="same")[pad:-pad]

    s_nodes = np.linspace(0, s_total, num_nodes)
    return s_nodes, np.interp(s_nodes, s_raw, kappa_smooth), s_raw, kappa_raw


def spline_curvature_monza(x_raw, y_raw, num_nodes=301, s_smooth=5.0):
    """Periodic quintic spline — matches updated tracks.py load_geojson."""
    if np.hypot(x_raw[-1]-x_raw[0], y_raw[-1]-y_raw[0]) < 1.0:
        xf, yf = x_raw[:-1], y_raw[:-1]
    else:
        xf, yf = x_raw, y_raw
    dx = np.diff(np.append(xf, xf[0]))
    dy = np.diff(np.append(yf, yf[0]))
    sf = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2+dy**2))])
    u  = sf[:-1] / sf[-1]
    tck, _ = splprep([xf, yf], u=u, s=s_smooth, k=5, per=True)

    n_fine = max(10*len(xf), 5000)
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    dxy    = splev(u_fine, tck, der=1)
    ddxy   = splev(u_fine, tck, der=2)
    dx_f, dy_f   = np.asarray(dxy[0]),  np.asarray(dxy[1])
    ddx_f, ddy_f = np.asarray(ddxy[0]), np.asarray(ddxy[1])
    speed_f = np.sqrt(dx_f**2+dy_f**2)
    du_val  = u_fine[1]-u_fine[0]
    s_fine  = np.concatenate([[0.0], np.cumsum(0.5*(speed_f[:-1]+speed_f[1:])*du_val)])
    kappa_fine = (dx_f*ddy_f - dy_f*ddx_f) / speed_f**3

    s_nodes = np.linspace(0.0, s_fine[-1], num_nodes)
    return s_nodes, np.interp(s_nodes, s_fine, kappa_fine)


# ---------------------------------------------------------------------------
# Compute all curves
# ---------------------------------------------------------------------------
NUM_NODES = 301
csv_berlin = TRACKS_DIR / "berlin_2018.csv"

# Berlin
s_gauss_b, k_gauss_b, s_raw_b, k_raw_b = gaussian_curvature_berlin(csv_berlin, NUM_NODES, 3.0)
s_sp01_b,  k_sp01_b  = spline_curvature_berlin(csv_berlin, NUM_NODES, 0.1)
s_sp10_b,  k_sp10_b  = spline_curvature_berlin(csv_berlin, NUM_NODES, 1.0)
s_sp50_b,  k_sp50_b  = spline_curvature_berlin(csv_berlin, NUM_NODES, 5.0)

# Monza
xm, ym = load_monza_coords()
s_gauss_m, k_gauss_m, s_raw_m, k_raw_m = gaussian_curvature_monza(xm, ym, NUM_NODES, 3.0)
s_sp01_m,  k_sp01_m  = spline_curvature_monza(xm, ym, NUM_NODES, 0.1)
s_sp10_m,  k_sp10_m  = spline_curvature_monza(xm, ym, NUM_NODES, 1.0)
s_sp50_m,  k_sp50_m  = spline_curvature_monza(xm, ym, NUM_NODES, 5.0)  # final used

# ---------------------------------------------------------------------------
# Plot — 3 rows x 2 cols, matching test_smoothing.py style
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle("Curvature Smoothing: Raw vs Gaussian vs Spline — Berlin 2018 & Monza",
             fontsize=13, fontweight="bold")

lw = 1.5

# Row 0: full profiles
ax = axes[0, 0]
ax.plot(s_raw_b,   k_raw_b,   color="0.75", lw=0.8, label="raw (finite diff)")
ax.plot(s_gauss_b, k_gauss_b, "b-",  lw=lw,   label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_b,  k_sp01_b,  "r-",  lw=lw,   label="Spline s=0.1 ✓")
ax.plot(s_sp10_b,  k_sp10_b,  "g--", lw=1.2,  label="Spline s=1.0")
ax.plot(s_sp50_b,  k_sp50_b,  "m:",  lw=1.2,  label="Spline s=5.0")
ax.set_title("Berlin 2018 — Full Curvature Profile")
ax.set_ylabel(r"$\kappa$ (1/m)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(s_raw_m,   k_raw_m,   color="0.75", lw=0.8, label="raw (finite diff)")
ax.plot(s_gauss_m, k_gauss_m, "b-",  lw=lw,   label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_m,  k_sp01_m,  "r-",  lw=1.2,  label="Spline s=0.1")
ax.plot(s_sp10_m,  k_sp10_m,  "g--", lw=1.2,  label="Spline s=1.0")
ax.plot(s_sp50_m,  k_sp50_m,  "m-",  lw=lw+0.3, label="Spline s=5.0 ✓")
ax.set_title("Monza (GeoJSON it-1922) — Full Curvature Profile")
ax.set_ylabel(r"$\kappa$ (1/m)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Row 1: zoom
# Berlin zoom s in [400, 900]
mask_b = (s_gauss_b >= 400) & (s_gauss_b <= 900)
mask_rb = (s_raw_b >= 400) & (s_raw_b <= 900)
ax = axes[1, 0]
ax.plot(s_raw_b[mask_rb],   k_raw_b[mask_rb],   color="0.75", lw=0.8, label="raw")
ax.plot(s_gauss_b[mask_b],  k_gauss_b[mask_b],  "b-",  lw=lw,  label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_b[mask_b],   k_sp01_b[mask_b],   "r-",  lw=lw,  label="Spline s=0.1 ✓")
ax.plot(s_sp10_b[mask_b],   k_sp10_b[mask_b],   "g--", lw=1.2, label="Spline s=1.0")
ax.set_title(r"Zoom: $s \in [400, 900]$ m — corner detail")
ax.set_ylabel(r"$\kappa$ (1/m)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Monza zoom: center on max |kappa| of s=5.0 spline
idx_max = np.argmax(np.abs(k_sp50_m))
sc = s_sp50_m[idx_max]
s_lo, s_hi = max(0, sc - 400), sc + 600
mask_m  = (s_gauss_m >= s_lo) & (s_gauss_m <= s_hi)
mask_rm = (s_raw_m   >= s_lo) & (s_raw_m   <= s_hi)
ax = axes[1, 1]
ax.plot(s_raw_m[mask_rm],   k_raw_m[mask_rm],   color="0.75", lw=0.8, label="raw")
ax.plot(s_gauss_m[mask_m],  k_gauss_m[mask_m],  "b-",  lw=lw,    label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_m[mask_m],   k_sp01_m[mask_m],   "r-",  lw=1.2,   label="Spline s=0.1")
ax.plot(s_sp50_m[mask_m],   k_sp50_m[mask_m],   "m-",  lw=lw+0.3, label="Spline s=5.0 ✓")
ax.set_title(f"Zoom: $s \\in [{s_lo:.0f}, {s_hi:.0f}]$ m — max $|\\kappa|$ region")
ax.set_ylabel(r"$\kappa$ (1/m)"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# Row 2: |dkappa/ds|
ds_b = np.diff(s_gauss_b).mean()
ds_m = np.diff(s_gauss_m).mean()

ax = axes[2, 0]
ax.plot(s_gauss_b[1:], np.abs(np.diff(k_gauss_b))/ds_b, "b-",  lw=lw,  alpha=0.8, label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_b[1:],  np.abs(np.diff(k_sp01_b))/ds_b,  "r-",  lw=lw,  alpha=0.8, label="Spline s=0.1 ✓")
ax.plot(s_sp10_b[1:],  np.abs(np.diff(k_sp10_b))/ds_b,  "g--", lw=1.2, alpha=0.8, label="Spline s=1.0")
ax.set_title(r"$|d\kappa/ds|$ — lower = smoother")
ax.set_ylabel(r"$|d\kappa/ds|$ (1/m²)"); ax.set_xlabel("Arc length s (m)")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax.set_ylim(0, np.percentile(np.abs(np.diff(k_gauss_b))/ds_b, 99)*1.5)

ax = axes[2, 1]
ax.plot(s_gauss_m[1:], np.abs(np.diff(k_gauss_m))/ds_m, "b-",  lw=lw,    alpha=0.8, label=r"Gaussian $\sigma$=3 m")
ax.plot(s_sp01_m[1:],  np.abs(np.diff(k_sp01_m))/ds_m,  "r-",  lw=1.2,   alpha=0.8, label="Spline s=0.1")
ax.plot(s_sp50_m[1:],  np.abs(np.diff(k_sp50_m))/ds_m,  "m-",  lw=lw+0.3, alpha=0.8, label="Spline s=5.0 ✓")
ax.set_title(r"$|d\kappa/ds|$ — lower = smoother")
ax.set_ylabel(r"$|d\kappa/ds|$ (1/m²)"); ax.set_xlabel("Arc length s (m)")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax.set_ylim(0, np.percentile(np.abs(np.diff(k_gauss_m))/ds_m, 99)*1.5)

fig.tight_layout(rect=[0, 0, 1, 0.96])
out_path = OUT_DIR / "smoothing_comparison.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved {out_path}")
