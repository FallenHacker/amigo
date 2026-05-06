"""
Curvature Smoothing Comparison — Berlin 2018 & Monza (GeoJSON)
=============================================================
Produces a 2-column × 3-row figure:
  Row 0: full curvature profile (raw + Gaussian + spline variants)
  Row 1: zoom into a corner section
  Row 2: curvature rate of change |dκ/ds|

Run:
    python test_smoothing_both.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import splprep, splev

TRACKS_DIR = Path(__file__).resolve().parent / "tracks"


# ── helpers ──────────────────────────────────────────────────────────────────

def _dedupe_xy(x, y, eps=1e-9):
    """Drop consecutive duplicate/near-duplicate points."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if len(x) <= 1:
        return x, y
    dx = np.diff(x)
    dy = np.diff(y)
    keep = np.hypot(dx, dy) > eps
    keep = np.concatenate([[True], keep])
    return x[keep], y[keep]


def gaussian_curvature(csv_path, num_nodes=301, smooth_sigma=3.0):
    """Finite-difference curvature with Gaussian post-smoothing."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]
    return gaussian_curvature_xy(x_raw, y_raw, num_nodes=num_nodes, smooth_sigma=smooth_sigma)


def gaussian_curvature_xy(x_raw, y_raw, num_nodes=301, smooth_sigma=3.0):
    """Finite-difference curvature with Gaussian post-smoothing (x/y arrays)."""
    x_raw, y_raw = _dedupe_xy(x_raw, y_raw)
    if len(x_raw) < 10:
        raise ValueError("Not enough unique points to compute curvature.")

    n_wrap = min(5, len(x_raw))
    x_cl = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_cl = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx, dy = np.diff(x_cl), np.diff(y_cl)
    s_cl = np.concatenate([[0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    s_total = s_cl[len(x_raw)]
    s_raw = s_cl[: len(x_raw)]

    dxds  = np.gradient(x_cl, s_cl)
    dyds  = np.gradient(y_cl, s_cl)
    d2xds = np.gradient(dxds, s_cl)
    d2yds = np.gradient(dyds, s_cl)
    denom = (dxds**2 + dyds**2) ** 1.5
    denom = np.where(denom < 1e-12, 1e-12, denom)
    kappa_raw = ((dxds * d2yds - dyds * d2xds) / denom)[: len(x_raw)]

    ds_avg = s_total / len(s_raw)
    sigma_pts = max(1, int(smooth_sigma / ds_avg))
    ksz = 6 * sigma_pts + 1
    kx  = np.arange(ksz) - ksz // 2
    kern = np.exp(-0.5 * (kx / sigma_pts) ** 2)
    kern /= kern.sum()
    pad = ksz
    kp  = np.concatenate([kappa_raw[-pad:], kappa_raw, kappa_raw[:pad]])
    ks  = np.convolve(kp, kern, mode="same")[pad:-pad]

    s_nodes = np.linspace(0, s_total, num_nodes)
    return s_nodes, np.interp(s_nodes, s_raw, ks), s_raw, kappa_raw


def spline_curvature(csv_path, num_nodes=301, s_smooth=0.1):
    """Quintic periodic spline curvature."""
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw, y_raw = data[:, 0], data[:, 1]
    return spline_curvature_xy(x_raw, y_raw, num_nodes=num_nodes, s_smooth=s_smooth)


def spline_curvature_xy(x_raw, y_raw, num_nodes=301, s_smooth=0.1, s_total_override=None):
    """Quintic periodic spline curvature (x/y arrays)."""
    x_raw, y_raw = _dedupe_xy(x_raw, y_raw)
    if len(x_raw) < 10:
        raise ValueError("Not enough unique points to fit spline.")

    dx_raw = np.diff(x_raw)
    dy_raw = np.diff(y_raw)
    s_raw  = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_raw**2 + dy_raw**2))])

    n_wrap = min(5, len(x_raw))
    x_cl = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_cl = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx_c = np.diff(x_cl)
    dy_c = np.diff(y_cl)
    s_cl  = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])

    # splprep expects strictly increasing parameter values
    if np.any(np.diff(s_cl) <= 0):
        x_cl, y_cl = _dedupe_xy(x_cl, y_cl)
        dx_c = np.diff(x_cl)
        dy_c = np.diff(y_cl)
        s_cl = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])

    u_param = s_cl / s_cl[-1]
    tck, _ = splprep([x_cl, y_cl], u=u_param, s=s_smooth, k=5, per=True)

    n_fine = max(10 * len(x_raw), 5000)
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    dxy  = splev(u_fine, tck, der=1)
    ddxy = splev(u_fine, tck, der=2)
    dx_f, dy_f   = np.asarray(dxy[0]),  np.asarray(dxy[1])
    ddx_f, ddy_f = np.asarray(ddxy[0]), np.asarray(ddxy[1])

    speed_f = np.sqrt(dx_f**2 + dy_f**2)
    speed_f = np.where(speed_f < 1e-12, 1e-12, speed_f)
    du = u_fine[1] - u_fine[0]
    s_fine = np.concatenate([[0.0], np.cumsum(0.5 * (speed_f[:-1] + speed_f[1:]) * du)])
    kappa_fine = (dx_f * ddy_f - dy_f * ddx_f) / speed_f**3

    if s_total_override is not None:
        s_total_override = float(s_total_override)
        if s_total_override <= 0:
            raise ValueError("s_total_override must be positive.")
        scale = s_total_override / float(s_fine[-1])
        s_fine = s_fine * scale
        s_nodes = np.linspace(0.0, s_total_override, num_nodes)
    else:
        s_nodes = np.linspace(0.0, float(s_fine[-1]), num_nodes)
    return s_nodes, np.interp(s_nodes, s_fine, kappa_fine)


# ── per-track smoothness summary ─────────────────────────────────────────────

def smoothness_summary(label, kappa, ds):
    dkds = np.abs(np.diff(kappa)) / ds
    print(f"  {label:20s}: max={dkds.max():.5f}  mean={dkds.mean():.5f}  1/m²")


def zoom_around_peak_kappa(s_grid, kappa, s_max, half_width=400.0):
    """
    Window [s_peak - half_width, s_peak + half_width] around max |κ| on s_grid,
    clamped to [0, s_max]. half_width ≈ 400 m → ~800 m of corner detail.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    i = int(np.argmax(np.abs(kappa)))
    s_peak = float(s_grid[i])
    z0 = max(0.0, s_peak - half_width)
    z1 = min(float(s_max), s_peak + half_width)
    if z1 - z0 < 250.0:
        z0 = max(0.0, s_peak - 250.0)
        z1 = min(float(s_max), s_peak + 250.0)
    return (z0, z1), s_peak


# ── plot one track (3 rows) into a column of axes ────────────────────────────

def plot_track_column(axes_col, *, csv_path=None, xy_raw=None, track=None, track_label, zoom_range=None):
    """Fill a 3-element column of axes for one track."""
    num_nodes = 301

    provided = sum(x is not None for x in (csv_path, xy_raw, track))
    if provided != 1:
        raise ValueError("Provide exactly one of csv_path, xy_raw, or track.")

    if csv_path is not None:
        s_gauss, kappa_gauss, s_raw, kappa_raw = gaussian_curvature(
            csv_path, num_nodes, smooth_sigma=3.0
        )
        s_sp01, kappa_sp01 = spline_curvature(csv_path, num_nodes, s_smooth=0.1)
        s_sp10, kappa_sp10 = spline_curvature(csv_path, num_nodes, s_smooth=1.0)
        s_sp50, kappa_sp50 = spline_curvature(csv_path, num_nodes, s_smooth=5.0)
    elif xy_raw is not None:
        x_raw, y_raw = xy_raw
        s_gauss, kappa_gauss, s_raw, kappa_raw = gaussian_curvature_xy(
            x_raw, y_raw, num_nodes, smooth_sigma=3.0
        )
        s_sp01, kappa_sp01 = spline_curvature_xy(x_raw, y_raw, num_nodes, s_smooth=0.1)
        s_total = float(s_raw[-1])
        s_sp10, kappa_sp10 = spline_curvature_xy(x_raw, y_raw, num_nodes, s_smooth=1.0, s_total_override=s_total)
        s_sp50, kappa_sp50 = spline_curvature_xy(x_raw, y_raw, num_nodes, s_smooth=5.0, s_total_override=s_total)
    else:
        # Prefer the already-projected raw coordinates and arc-length from the track loader
        x_raw = np.asarray(track.raw_x, dtype=float)
        y_raw = np.asarray(track.raw_y, dtype=float)
        s_raw = np.asarray(track.raw_s, dtype=float)

        # Raw curvature from finite differences on the provided arc-length grid
        dxds = np.gradient(x_raw, s_raw)
        dyds = np.gradient(y_raw, s_raw)
        d2xds = np.gradient(dxds, s_raw)
        d2yds = np.gradient(dyds, s_raw)
        denom = (dxds**2 + dyds**2) ** 1.5
        denom = np.where(denom < 1e-12, 1e-12, denom)
        kappa_raw = (dxds * d2yds - dyds * d2xds) / denom

        # Gaussian smoothing directly on curvature (σ in meters along s)
        ds_avg = float(s_raw[-1] / max(len(s_raw) - 1, 1))
        sigma_pts = max(1, int(3.0 / max(ds_avg, 1e-6)))
        ksz = 6 * sigma_pts + 1
        kx = np.arange(ksz) - ksz // 2
        kern = np.exp(-0.5 * (kx / sigma_pts) ** 2)
        kern /= kern.sum()
        pad = ksz
        kp = np.concatenate([kappa_raw[-pad:], kappa_raw, kappa_raw[:pad]])
        kappa_gauss_raw = np.convolve(kp, kern, mode="same")[pad:-pad]

        # Spline-smoothed curvature is already computed by the loader on uniform nodes
        s_gauss = np.linspace(0.0, float(s_raw[-1]), num_nodes)
        kappa_gauss = np.interp(s_gauss, s_raw, kappa_gauss_raw)
        kappa_raw_i = np.interp(s_gauss, s_raw, kappa_raw)

        s_raw = s_raw
        kappa_raw = kappa_raw

        # Use the loader's spline output for s=0.1, and re-fit for other s for comparison
        s_sp01 = np.asarray(track.s, dtype=float)
        kappa_sp01 = np.asarray(track.kappa, dtype=float)

        # For s=1 and s=5, reuse periodic fitter on same total arc length as raw polyline
        s_total_poly = float(s_raw[-1])
        s_sp10, kappa_sp10 = spline_curvature_xy(
            x_raw, y_raw, num_nodes, s_smooth=1.0, s_total_override=s_total_poly
        )
        s_sp50, kappa_sp50 = spline_curvature_xy(
            x_raw, y_raw, num_nodes, s_smooth=5.0, s_total_override=s_total_poly
        )

        # Override full-profile raw/gaussian x-axis to be consistent (uniform nodes)
        s_raw = s_raw
        # In the full-profile plot we will still show raw samples (s_raw,kappa_raw)
        # but the smoothed curves are on s_gauss.

    ds = np.diff(s_gauss).mean()

    s_lap = float(s_gauss[-1])
    if zoom_range is None:
        zoom_range, s_peak = zoom_around_peak_kappa(s_sp01, kappa_sp01, s_lap, half_width=400.0)
        print(f"  {track_label}: auto zoom around max |κ| at s ≈ {s_peak:.0f} m → [{zoom_range[0]:.0f}, {zoom_range[1]:.0f}] m")

    # ── Row 0: full profile ──────────────────────────────────────────────────
    ax = axes_col[0]
    ax.plot(s_raw,   kappa_raw,   color="0.75", lw=0.7, label="raw (finite diff)")
    ax.plot(s_gauss, kappa_gauss, "b-",  lw=1.5, label="Gaussian σ=3 m")
    ax.plot(s_sp01,  kappa_sp01,  "r-",  lw=1.5, label="Spline s=0.1 ✓")
    ax.plot(s_sp10,  kappa_sp10,  "g--", lw=1.2, label="Spline s=1.0")
    ax.plot(s_sp50,  kappa_sp50,  "m:",  lw=1.2, label="Spline s=5.0")
    ax.set_title(f"{track_label} — Full Curvature Profile", fontsize=10)
    ax.set_ylabel("κ (1/m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.0, float(s_gauss[-1]))

    # ── Row 1: zoom ──────────────────────────────────────────────────────────
    ax = axes_col[1]
    z0, z1 = zoom_range
    mask_raw   = (s_raw   >= z0) & (s_raw   <= z1)
    mask_nodes = (s_gauss >= z0) & (s_gauss <= z1)
    ax.plot(s_raw[mask_raw],     kappa_raw[mask_raw],     color="0.75", lw=0.7, label="raw")
    ax.plot(s_gauss[mask_nodes], kappa_gauss[mask_nodes], "b-",  lw=2.0, label="Gaussian σ=3 m")
    ax.plot(s_sp01[mask_nodes],  kappa_sp01[mask_nodes],  "r-",  lw=2.0, label="Spline s=0.1 ✓")
    ax.plot(s_sp10[mask_nodes],  kappa_sp10[mask_nodes],  "g--", lw=1.5, label="Spline s=1.0")
    ax.set_title(f"Zoom: s ∈ [{z0:.0f}, {z1:.0f}] m — max |κ| region", fontsize=10)
    ax.set_ylabel("κ (1/m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(z0, z1)

    # ── Row 2: |dκ/ds| ──────────────────────────────────────────────────────
    ax = axes_col[2]
    ax.plot(s_gauss[1:], np.abs(np.diff(kappa_gauss)) / ds, "b-",  lw=1.2, alpha=0.8, label="Gaussian σ=3 m")
    ax.plot(s_sp01[1:],  np.abs(np.diff(kappa_sp01))  / ds, "r-",  lw=1.2, alpha=0.8, label="Spline s=0.1 ✓")
    ax.plot(s_sp10[1:],  np.abs(np.diff(kappa_sp10))  / ds, "g--", lw=1.0, alpha=0.8, label="Spline s=1.0")
    ax.set_title("|dκ/ds| — lower = smoother", fontsize=10)
    ax.set_ylabel("|dκ/ds| (1/m²)")
    ax.set_xlabel("Arc length s (m)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0.0, float(s_gauss[-1]))
    ylim_top = np.nanpercentile(np.abs(np.diff(kappa_gauss)) / ds, 99) * 1.5
    if not np.isfinite(ylim_top) or ylim_top <= 0:
        ylim_top = 1.0
    ax.set_ylim(0, ylim_top)

    # Print summary
    print(f"\n{track_label} — smoothness summary (max |dκ/ds|):")
    for lbl, kap in [
        ("Gaussian σ=3",  kappa_gauss),
        ("Spline s=0.1",  kappa_sp01),
        ("Spline s=1.0",  kappa_sp10),
        ("Spline s=5.0",  kappa_sp50),
    ]:
        smoothness_summary(lbl, kap, ds)

    return s_gauss, kappa_sp01  # return chosen (s=0.1) for reference


# ── main ─────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 2, figsize=(18, 14))
fig.suptitle(
    "Curvature Smoothing: Raw vs Gaussian vs Spline — Berlin 2018 & Monza",
    fontsize=12, fontweight="bold",
)

plot_track_column(
    axes[:, 0],
    csv_path=TRACKS_DIR / "berlin_2018.csv",
    track_label="Berlin 2018",
    zoom_range=(400, 900),
)

try:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "race_double_track"))
    from tracks import monza as monza_geojson

    monza_track = monza_geojson(num_nodes=301, s_smooth=0.1, half_width=6.0)
    plot_track_column(
        axes[:, 1],
        track_label="Monza (GeoJSON it-1922)",
        zoom_range=None,  # auto: window around largest |κ| on spline s=0.1
        track=monza_track,
    )
except Exception as exc:
    raise RuntimeError(
        "Failed to load Monza GeoJSON track. "
        "Make sure amigo/examples/race_double_track/tracks.py and it-1922.geojson are present."
    ) from exc

fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig("smoothing_comparison_both.png", dpi=150)
print("\nSaved smoothing_comparison_both.png")
print("Done.")
