"""
Track loading and processing for racecar lap time optimization.
Tracks are stored as CSV files (TUMFTM format) in the tracks/ directory.
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass
from scipy.interpolate import splprep, splev

TRACKS_DIR = Path(__file__).resolve().parent / "tracks"


@dataclass
class Track:
    name: str
    s_total: float  # total track length [m]
    s: np.ndarray  # arc length at each node [m]
    kappa: np.ndarray  # curvature at each node [1/m]
    x: np.ndarray  # centerline x [m]
    y: np.ndarray  # centerline y [m]
    w_right: np.ndarray  # half-width to the right [m]
    w_left: np.ndarray  # half-width to the left [m]

    raw_x: np.ndarray
    raw_y: np.ndarray
    raw_s: np.ndarray
    raw_w_right: np.ndarray
    raw_w_left: np.ndarray


def _load_csv(csv_path, num_nodes, s_smooth=0.1):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    x_raw = data[:, 0]
    y_raw = data[:, 1]
    w_right_raw = data[:, 2]
    w_left_raw = data[:, 3]

    # --- Step 1: compute raw arc length for the open centerline ---
    dx_raw = np.diff(x_raw)
    dy_raw = np.diff(y_raw)
    s_raw = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_raw**2 + dy_raw**2))])

    # --- Step 2: close the loop for spline fitting ---
    # Append a few wrap-around points so the spline is periodic at s_total
    n_wrap = min(5, len(x_raw))
    x_closed = np.concatenate([x_raw, x_raw[:n_wrap]])
    y_closed = np.concatenate([y_raw, y_raw[:n_wrap]])
    dx_c = np.diff(x_closed)
    dy_c = np.diff(y_closed)
    s_closed = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_c**2 + dy_c**2))])
    s_total = s_closed[len(x_raw)]  # arc length of one full lap

    # --- Step 3: fit a smoothing spline to (x, y) vs arc length ---
    # s_smooth controls the trade-off: 0 = interpolating, larger = smoother.
    # splprep fits a parametric spline; we use arc length as the parameter.
    u_param = s_closed / s_closed[-1]  # normalise to [0, 1]
    tck, _ = splprep(
        [x_closed, y_closed],
        u=u_param,
        s=s_smooth,
        k=5,          # quintic spline for smooth second derivatives
        per=True,     # enforce periodic boundary conditions
    )

    # --- Step 4: evaluate spline and its derivatives on a fine grid ---
    n_fine = max(10 * len(x_raw), 5000)
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)

    xy   = splev(u_fine, tck, der=0)
    dxy  = splev(u_fine, tck, der=1)
    ddxy = splev(u_fine, tck, der=2)

    x_fine  = np.asarray(xy[0])
    y_fine  = np.asarray(xy[1])
    dx_f    = np.asarray(dxy[0])
    dy_f    = np.asarray(dxy[1])
    ddx_f   = np.asarray(ddxy[0])
    ddy_f   = np.asarray(ddxy[1])

    # Arc length along the fine grid (integrate |dr/du| du)
    speed_f = np.sqrt(dx_f**2 + dy_f**2)
    du = u_fine[1] - u_fine[0]
    s_fine = np.concatenate([[0.0], np.cumsum(0.5 * (speed_f[:-1] + speed_f[1:]) * du)])
    s_total_fine = s_fine[-1]

    # Analytic curvature: κ = (x'·y'' - y'·x'') / (x'^2 + y'^2)^(3/2)
    denom = speed_f**3
    kappa_fine = (dx_f * ddy_f - dy_f * ddx_f) / denom

    # --- Step 5: resample to evenly-spaced arc-length nodes ---
    s_nodes = np.linspace(0.0, s_total_fine, num_nodes)
    kappa_nodes   = np.interp(s_nodes, s_fine, kappa_fine)
    x_nodes       = np.interp(s_nodes, s_fine, x_fine)
    y_nodes       = np.interp(s_nodes, s_fine, y_fine)
    w_right_nodes = np.interp(s_nodes, np.linspace(0.0, s_total_fine, num_nodes),
                              np.interp(np.linspace(0.0, s_total_fine, num_nodes),
                                        s_raw * (s_total_fine / s_total), w_right_raw))
    w_left_nodes  = np.interp(s_nodes, np.linspace(0.0, s_total_fine, num_nodes),
                              np.interp(np.linspace(0.0, s_total_fine, num_nodes),
                                        s_raw * (s_total_fine / s_total), w_left_raw))

    name = csv_path.stem
    return Track(
        name=name,
        s_total=s_total_fine,
        s=s_nodes,
        kappa=kappa_nodes,
        x=x_nodes,
        y=y_nodes,
        w_right=w_right_nodes,
        w_left=w_left_nodes,
        raw_x=x_raw,
        raw_y=y_raw,
        raw_s=s_raw,
        raw_w_right=w_right_raw,
        raw_w_left=w_left_raw,
    )


def load_track(name, num_nodes=301, s_smooth=0.1):
    csv_path = TRACKS_DIR / f"{name}.csv"
    if not csv_path.exists():
        available = list_tracks()
        raise FileNotFoundError(
            f"Track '{name}' not found. Available tracks: {available}"
        )
    return _load_csv(csv_path, num_nodes, s_smooth)


def list_tracks():
    return sorted(p.stem for p in TRACKS_DIR.glob("*.csv"))


def berlin_2018(num_nodes=301, s_smooth=0.1):
    return load_track("berlin_2018", num_nodes, s_smooth)


def modena_2019(num_nodes=301, s_smooth=0.1):
    return load_track("modena_2019", num_nodes, s_smooth)


def handling_track(num_nodes=301, s_smooth=0.1):
    return load_track("handling_track", num_nodes, s_smooth)


def rounded_rectangle(num_nodes=301, s_smooth=0.1):
    return load_track("rounded_rectangle", num_nodes, s_smooth)


def oval_dymos(num_nodes=301):
    """Analytically defined oval matching the Dymos racecar example track.

    Nine segments (counterclockwise, all turns are left):
        150 m straight  ->  R=50  quarter-circle  ->  100 m straight  ->
        R=90  quarter-circle  ->  300 m straight  ->  R=50  quarter-circle  ->
        100 m straight  ->  R=90  quarter-circle  ->  155 m straight

    Total arc length: 805 + 140*pi ~ 1244.8 m
    Track width: uniform +/- 4 m (8 m total).

    Curvature is computed by replicating the Dymos get_track_points +
    get_spline pipeline (dymos/examples/racecar/spline.py).
    """
    from scipy import interpolate as sci_interp

    # [type, length_or_sweep, radius, direction]
    # type: 0=straight, 1=corner; direction: 0=left, 1=right, -1=N/A
    segs_dymos = [
        [0, 150.0, 0.0, -1],
        [1, np.pi / 2, 50.0, 0],
        [0, 100.0, 0.0, -1],
        [1, np.pi / 2, 90.0, 0],
        [0, 300.0, 0.0, -1],
        [1, np.pi / 2, 50.0, 0],
        [0, 100.0, 0.0, -1],
        [1, np.pi / 2, 90.0, 0],
        [0, 155.0, 0.0, -1],
    ]

    pos = np.array([0.0, 0.0])
    direction = np.array([1.0, 0.0])
    points = [[0.0, 0.0]]

    for seg in segs_dymos:
        seg_type, length, radius, side = seg
        if seg_type == 0:
            for j in range(1, int(length) - 1):
                if j % 5 == 0:
                    points.append(list(pos + direction * j))
            pos = pos + direction * length
        else:
            if side == 0:
                normal = np.array([-direction[1], direction[0]])
            else:
                normal = np.array([direction[1], -direction[0]])
            xc = pos[0] + radius * normal[0]
            yc = pos[1] + radius * normal[1]
            theta_line = np.arctan2(direction[1], direction[0])
            theta_0 = np.arctan2(pos[1] - yc, pos[0] - xc)
            if side == 0:
                theta_end = theta_0 + length
                direction = np.array(
                    [np.cos(theta_line + length), np.sin(theta_line + length)]
                )
            else:
                theta_end = theta_0 - length
                direction = np.array(
                    [np.cos(theta_line - length), np.sin(theta_line - length)]
                )
            theta_vec = np.linspace(theta_0, theta_end, 100)
            xarc = xc + radius * np.cos(theta_vec)
            yarc = yc + radius * np.sin(theta_vec)
            for j in range(len(xarc)):
                if j % 10 == 0:
                    points.append([xarc[j], yarc[j]])
            pos = np.array([xarc[-1], yarc[-1]])

    pts = np.array(points)

    tck, u_knots = sci_interp.splprep(pts.T, s=0.0, k=5)
    interval = 0.0001
    u_fine = np.arange(0, 1.0, interval)
    n_fine = len(u_fine)

    xy_fine = sci_interp.splev(u_fine, tck, der=0)
    dxy_fine = sci_interp.splev(u_fine, tck, der=1)
    ddxy_fine = sci_interp.splev(u_fine, tck, der=2)

    x_fine = np.asarray(xy_fine[0])
    y_fine = np.asarray(xy_fine[1])
    dx = np.asarray(dxy_fine[0])
    dy = np.asarray(dxy_fine[1])
    ddx = np.asarray(ddxy_fine[0])
    ddy = np.asarray(ddxy_fine[1])

    speed = np.sqrt(dx**2 + dy**2)
    curv = (dx * ddy - dy * ddx) / speed**3

    # Integrate arc length (u is not arc length)
    du = u_fine[1] - u_fine[0]
    s_from_u = np.zeros(n_fine)
    s_from_u[1:] = np.cumsum(0.5 * (speed[:-1] + speed[1:]) * du)
    s_total_spline = s_from_u[-1]

    s_total_nominal = sum(
        seg[1] if seg[0] == 0 else seg[1] * seg[2] for seg in segs_dymos
    )

    # Map optimization nodes to curvature index (replicates Dymos curvature.py)
    s_nodes = np.linspace(0, s_total_nominal, num_nodes)
    indices = np.floor(s_nodes / s_total_nominal * n_fine).astype(int)
    indices = np.minimum(indices, n_fine - 1)
    kappa_nodes = curv[indices]
    x_nodes = x_fine[indices]
    y_nodes = y_fine[indices]

    s_fine_al = s_from_u * (s_total_nominal / s_total_spline)
    w_fine = 4.0 * np.ones(n_fine)

    return Track(
        name="oval_dymos",
        s_total=s_total_nominal,
        s=s_nodes,
        kappa=kappa_nodes,
        x=x_nodes,
        y=y_nodes,
        w_right=4.0 * np.ones(num_nodes),
        w_left=4.0 * np.ones(num_nodes),
        raw_x=x_fine,
        raw_y=y_fine,
        raw_s=s_fine_al,
        raw_w_right=w_fine,
        raw_w_left=w_fine,
    )


def load_geojson(geojson_path, num_nodes=101, s_smooth=0.5, half_width=6.0):
    """
    Load a circuit from a GeoJSON file (bacinger/f1-circuits format).

    Parameters
    ----------
    geojson_path : str or Path
    num_nodes    : number of collocation nodes
    s_smooth     : spline smoothing factor (larger = smoother curvature)
    half_width   : constant track half-width [m] (default 6 m = 12 m total)

    Returns
    -------
    Track
    """
    import json

    geojson_path = Path(geojson_path)
    with open(geojson_path) as f:
        data = json.load(f)

    # Extract coordinates from LineString or MultiLineString
    coords = None
    for feature in data["features"]:
        geom = feature["geometry"]
        if geom["type"] == "LineString":
            coords = geom["coordinates"]
            break
        elif geom["type"] == "MultiLineString":
            # Concatenate all segments
            coords = []
            for seg in geom["coordinates"]:
                coords.extend(seg)
            break

    if coords is None:
        raise ValueError(
            f"No LineString or MultiLineString geometry found in {geojson_path}"
        )

    # Convert (lon, lat) -> local Cartesian (x, y) in metres
    # Equirectangular projection centred on track centroid
    lons = np.array([c[0] for c in coords])
    lats = np.array([c[1] for c in coords])

    lat0 = np.mean(lats)
    lon0 = np.mean(lons)
    R_earth = 6371000.0  # metres

    x_raw = np.radians(lons - lon0) * R_earth * np.cos(np.radians(lat0))
    y_raw = np.radians(lats - lat0) * R_earth

    # Ensure the loop is closed
    if np.hypot(x_raw[-1] - x_raw[0], y_raw[-1] - y_raw[0]) > 1.0:
        x_raw = np.append(x_raw, x_raw[0])
        y_raw = np.append(y_raw, y_raw[0])

    # Compute raw arc length
    dx = np.diff(x_raw)
    dy = np.diff(y_raw)
    s_raw = np.concatenate([[0.0], np.cumsum(np.sqrt(dx**2 + dy**2))])

    # Fit smoothing spline — periodic fit for a closed circuit
    # Remove the duplicate closing point before fitting periodic spline
    if np.hypot(x_raw[-1] - x_raw[0], y_raw[-1] - y_raw[0]) < 1.0:
        x_fit = x_raw[:-1]
        y_fit = y_raw[:-1]
    else:
        x_fit = x_raw
        y_fit = y_raw
    dx_fit = np.diff(np.append(x_fit, x_fit[0]))
    dy_fit = np.diff(np.append(y_fit, y_fit[0]))
    s_fit = np.concatenate([[0.0], np.cumsum(np.sqrt(dx_fit**2 + dy_fit**2))])
    u_param = s_fit[:-1] / s_fit[-1]
    tck, _ = splprep(
        [x_fit, y_fit],
        u=u_param,
        s=s_smooth,
        k=5,
        per=True,
    )
    s_total = s_fit[-1]

    # Evaluate on fine grid
    n_fine = max(10 * len(x_raw), 5000)
    u_fine = np.linspace(0.0, 1.0, n_fine, endpoint=False)
    xy   = splev(u_fine, tck, der=0)
    dxy  = splev(u_fine, tck, der=1)
    ddxy = splev(u_fine, tck, der=2)

    x_fine  = np.asarray(xy[0])
    y_fine  = np.asarray(xy[1])
    dx_f    = np.asarray(dxy[0])
    dy_f    = np.asarray(dxy[1])
    ddx_f   = np.asarray(ddxy[0])
    ddy_f   = np.asarray(ddxy[1])

    speed_f = np.sqrt(dx_f**2 + dy_f**2)
    du = u_fine[1] - u_fine[0]
    s_fine_al = np.concatenate([[0.0], np.cumsum(0.5 * (speed_f[:-1] + speed_f[1:]) * du)])
    s_total_fine = s_fine_al[-1]

    kappa_fine = (dx_f * ddy_f - dy_f * ddx_f) / speed_f**3

    # Resample to uniform nodes
    s_nodes = np.linspace(0.0, s_total_fine, num_nodes)
    kappa_nodes   = np.interp(s_nodes, s_fine_al, kappa_fine)
    x_nodes       = np.interp(s_nodes, s_fine_al, x_fine)
    y_nodes       = np.interp(s_nodes, s_fine_al, y_fine)
    w_right_nodes = np.full(num_nodes, half_width)
    w_left_nodes  = np.full(num_nodes, half_width)

    name = geojson_path.stem
    return Track(
        name=name,
        s_total=s_total_fine,
        s=s_nodes,
        kappa=kappa_nodes,
        x=x_nodes,
        y=y_nodes,
        w_right=w_right_nodes,
        w_left=w_left_nodes,
        raw_x=x_raw,
        raw_y=y_raw,
        raw_s=s_raw,
        raw_w_right=np.full(len(x_raw), half_width),
        raw_w_left=np.full(len(x_raw), half_width),
    )


def monza(num_nodes=101, s_smooth=5.0, half_width=6.0):
    """Autodromo Nazionale Monza — F1 circuit (it-1922)."""
    return load_geojson(
        TRACKS_DIR / "it-1922.geojson",
        num_nodes=num_nodes,
        s_smooth=s_smooth,
        half_width=half_width,
    )


def monaco(num_nodes=101, s_smooth=0.3, half_width=4.5):
    """Circuit de Monaco (mc-1929) — tight street circuit."""
    return load_geojson(
        TRACKS_DIR / "mc-1929.geojson",
        num_nodes=num_nodes,
        s_smooth=s_smooth,
        half_width=half_width,
    )
