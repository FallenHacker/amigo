"""
Visual comparison of Gaussian vs spline-based curvature smoothing
for the Berlin 2018 Formula E circuit.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import splprep, splev

TRACKS_DIR = Path(__file__).resolve().parent / "tracks"


def gaussian_curvature(csv_path, num_nodes=301, smooth_sigma=3.0):
    """Original Gaussian smoothing approach."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]

    n_wrap = min(5, len(x_raw))
    x_closed = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_closed = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx = np.diff(x_closed)
    dy = np.diff(y_closed)
    s_closed = np.concatenate([[0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    s_total = s_closed[len(x_raw)]
    s_raw = s_closed[: len(x_raw)]

    dxds = np.gradient(x_closed, s_closed)
    dyds = np.gradient(y_closed, s_closed)
    d2xds2 = np.gradient(dxds, s_closed)
    d2yds2 = np.gradient(dyds, s_closed)
    denom = (dxds**2 + dyds**2) ** 1.5
    kappa_raw = ((dxds * d2yds2 - dyds * d2xds2) / denom)[: len(x_raw)]

    ds_avg = s_total / len(s_raw)
    sigma_pts = max(1, int(smooth_sigma / ds_avg))
    kernel_size = 6 * sigma_pts + 1
    kernel_x = np.arange(kernel_size) - kernel_size // 2
    kernel = np.exp(-0.5 * (kernel_x / sigma_pts) ** 2)
    kernel /= kernel.sum()
    pad = kernel_size
    kappa_padded = np.concatenate([kappa_raw[-pad:], kappa_raw, kappa_raw[:pad]])
    kappa_smooth = np.convolve(kappa_padded, kernel, mode="same")[pad:-pad]

    s_nodes = np.linspace(0, s_total, num_nodes)
    return s_nodes, np.interp(s_nodes, s_raw, kappa_smooth), s_raw, kappa_raw


def spline_curvature(csv_path, num_nodes=301, s_smooth=0.1):
    """New spline-based approach."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]

    dx_raw = np.diff(x_raw)
    dy_raw = np.diff(y_raw)
    s_raw = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_raw**2 + dy_raw**2))])

    n_wrap = min(5, len(x_raw))
    x_closed = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_closed = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx_c = np.diff(x_closed)
    dy_c = np.diff(y_closed)
    s_closed = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])
    s_total = s_closed[len(x_raw)]

    u_param = s_closed / s_closed[-1]
    tck, _ = splprep([x_closed, y_closed], u=u_param, s=s_smooth, k=5, per=True)

    n_fine = max(10 * len(x_raw), 5000)
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    dxy  = splev(u_fine, tck, der=1)
    ddxy = splev(u_fine, tck, der=2)
    dx_f, dy_f = np.asarray(dxy[0]), np.asarray(dxy[1])
    ddx_f, ddy_f = np.asarray(ddxy[0]), np.asarray(ddxy[1])

    speed_f = np.sqrt(dx_f**2 + dy_f**2)
    du = u_fine[1] - u_fine[0]
    s_fine = np.concatenate([[0.0], np.cumsum(0.5 * (speed_f[:-1] + speed_f[1:]) * du)])
    kappa_fine = (dx_f * ddy_f - dy_f * ddx_f) / speed_f**3

    s_nodes = np.linspace(0.0, s_fine[-1], num_nodes)
    return s_nodes, np.interp(s_nodes, s_fine, kappa_fine)


csv_path = TRACKS_DIR / "berlin_2018.csv"
num_nodes = 301

s_gauss, kappa_gauss, s_raw, kappa_raw = gaussian_curvature(csv_path, num_nodes, smooth_sigma=3.0)
s_sp01,  kappa_sp01  = spline_curvature(csv_path, num_nodes, s_smooth=0.1)
s_sp10,  kappa_sp10  = spline_curvature(csv_path, num_nodes, s_smooth=1.0)
s_sp50,  kappa_sp50  = spline_curvature(csv_path, num_nodes, s_smooth=5.0)

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

# --- Plot 1: full curvature profile comparison ---
ax = axes[0]
ax.plot(s_raw, kappa_raw,   color="0.75", lw=0.8, label="raw (finite diff)")
ax.plot(s_gauss, kappa_gauss, "b-",  lw=1.5, label="Gaussian σ=3 m (old)")
ax.plot(s_sp01,  kappa_sp01,  "r-",  lw=1.5, label="Spline s=0.1 (new)")
ax.plot(s_sp10,  kappa_sp10,  "g--", lw=1.2, label="Spline s=1.0")
ax.plot(s_sp50,  kappa_sp50,  "m:",  lw=1.2, label="Spline s=5.0")
ax.set_xlabel("Arc length s (m)")
ax.set_ylabel("Curvature κ (1/m)")
ax.set_title("Berlin 2018 — Curvature Profile: Gaussian vs Spline Smoothing")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# --- Plot 2: zoom into a tight corner section ---
ax = axes[1]
mask = (s_gauss > 400) & (s_gauss < 900)
ax.plot(s_raw[(s_raw > 400) & (s_raw < 900)],
        kappa_raw[(s_raw > 400) & (s_raw < 900)],
        color="0.75", lw=0.8, label="raw")
ax.plot(s_gauss[mask], kappa_gauss[mask], "b-",  lw=2.0, label="Gaussian σ=3 m")
ax.plot(s_sp01[mask],  kappa_sp01[mask],  "r-",  lw=2.0, label="Spline s=0.1")
ax.plot(s_sp10[mask],  kappa_sp10[mask],  "g--", lw=1.5, label="Spline s=1.0")
ax.set_xlabel("Arc length s (m)")
ax.set_ylabel("Curvature κ (1/m)")
ax.set_title("Zoom: s ∈ [400, 900] m — corner detail")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# --- Plot 3: curvature rate of change (smoothness metric) ---
ax = axes[2]
ds = np.diff(s_gauss).mean()
ax.plot(s_gauss[1:], np.abs(np.diff(kappa_gauss)) / ds, "b-",  lw=1.2, alpha=0.8, label="Gaussian σ=3 m")
ax.plot(s_sp01[1:],  np.abs(np.diff(kappa_sp01))  / ds, "r-",  lw=1.2, alpha=0.8, label="Spline s=0.1")
ax.plot(s_sp10[1:],  np.abs(np.diff(kappa_sp10))  / ds, "g--", lw=1.0, alpha=0.8, label="Spline s=1.0")
ax.set_xlabel("Arc length s (m)")
ax.set_ylabel("|dκ/ds| (1/m²)")
ax.set_title("Curvature Rate of Change — lower = smoother")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, np.percentile(np.abs(np.diff(kappa_gauss)) / ds, 99) * 1.5)

fig.tight_layout()
fig.savefig("smoothing_comparison.png", dpi=150)
print("Saved smoothing_comparison.png")

# Print summary stats
print("\nSmoothness summary (max |dκ/ds|):")
for label, kappa in [("Gaussian σ=3", kappa_gauss), ("Spline s=0.1", kappa_sp01),
                      ("Spline s=1.0", kappa_sp10), ("Spline s=5.0", kappa_sp50)]:
    dkds = np.abs(np.diff(kappa)) / ds
    print(f"  {label:15s}: max={dkds.max():.5f}, mean={dkds.mean():.5f} 1/m²")

plt.show()
