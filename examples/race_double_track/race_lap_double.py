"""
Double-Track Minimum Lap Time Optimization (Christ et al. 2021)
===============================================================
Formula E vehicle model with full double-track dynamics:
  - 4-wheel Pacejka tire model (extended magic formula)
  - Quasi-steady-state normal load transfer (longitudinal + lateral)
  - Curvilinear arc-length domain formulation

State  x = [t, v, beta, omega_z, n, xi]   (6 states)
Control u = [delta, F_drive, F_brake, Gamma_y]  (4 controls)

Independent variable: arc length s along track centerline.

Reference:
  Christ, F., Wischnewski, A., Heilmeier, A., Lohmann, B. (2021).
  "Time-optimal trajectory planning for a race car with regenerative
  braking." Vehicle System Dynamics, 59(4), 588-612.
"""

import amigo as am
import numpy as np
import argparse
import json
import matplotlib.pyplot as plt
from pathlib import Path

from tracks import oval_dymos, berlin_2018, monza, monaco
from friction_map import fit_weights, mu_eval

# Per-node friction weights — populated after track load (Berlin only)
_mu_weights = None   # shape (num_nodes, n_gauss), or None for constant mu
_mu_n_q     = None   # Gaussian basis centers
_mu_sigma   = None   # Gaussian basis width

# ---------------------------------------------------------------------------
# Vehicle parameters — Formula E class (Christ et al. 2021)
# ---------------------------------------------------------------------------
g       = 9.81          # gravitational acceleration [m/s²]
m       = 1200.0        # vehicle mass [kg]
lf      = 1.5           # CG to front axle [m]
lr      = 1.4           # CG to rear axle [m]
L       = lf + lr       # wheelbase [m]
tw_f    = 1.6           # front track width [m]
tw_r    = 1.5           # rear track width [m]
tw_bar  = 0.5 * (tw_f + tw_r)  # mean track width [m]
b_veh   = 2.0           # vehicle width [m]
h_cog   = 0.4           # CG height [m]
Jzz     = 1260.0        # yaw moment of inertia [kg·m²]
A       = 1.0           # frontal area [m²]
cd      = 1.4           # drag coefficient
cL_f    = 2.4           # front downforce coefficient
cL_r    = 3.0           # rear downforce coefficient
fr      = 0.010         # rolling resistance coefficient
rho     = 1.2041        # air density [kg/m³]
P_max   = 270000.0      # max engine power [W]
F_drive_max  = 7100.0   # max drive force [N]
F_brake_min  = -20000.0 # max brake force [N] (negative)
delta_max_v  = 0.4      # max steering angle [rad]
v_max   = 42.5          # max speed [m/s]
k_drive = 0.0           # drive force distribution (0 = RWD)
k_brake = 0.7           # brake force distribution (front fraction)
k_roll  = 0.5           # roll moment distribution (front fraction)

# Pacejka tire parameters — front / rear
B_f, B_r   = 9.62, 8.62    # stiffness factor
C_f, C_r   = 2.59, 2.65    # shape factor
E_f, E_r   = 1.0,  1.0     # curvature factor
Fz0_f = Fz0_r = 3000.0     # nominal load [N]
eps_f  = -0.0813            # load degression front
eps_r  = -0.1263            # load degression rear
mu_f = mu_r = 1.0           # friction coefficient

# Mutual exclusion: F_drive * (-F_brake) <= EPS_EXCL
# Normalised as F_drive * (-F_brake) / EPS_EXCL <= 1
EPS_EXCL = F_drive_max * abs(F_brake_min)  # = 7100 * 20000 = 1.42e8

# Regularisation weights
EPS_DELTA = 1.0e-4   # r_delta: penalise (delta_{k+1} - delta_k)^2
EPS_FORCE = 1.0e-8   # r_F:     penalise (F*_{k+1} - F*_k)^2, F* = F_drive + F_brake

# ---------------------------------------------------------------------------
# Scaling — all NLP variables should be O(1)
# ---------------------------------------------------------------------------
scaling = {
    "t":       100.0,
    "v":        30.0,
    "beta":      0.1,
    "omega_z":   0.5,
    "n":         5.0,
    "xi":        0.1,
    "delta":     0.3,
    "F_drive": 5000.0,
    "F_brake": 10000.0,
    "Gamma_y": 3000.0,
}

S_t  = scaling["t"]
S_v  = scaling["v"]
S_b  = scaling["beta"]
S_w  = scaling["omega_z"]
S_n  = scaling["n"]
S_xi = scaling["xi"]
S_d  = scaling["delta"]
S_Fd = scaling["F_drive"]
S_Fb = scaling["F_brake"]
S_Gy = scaling["Gamma_y"]


# ---------------------------------------------------------------------------
# Helper: extended Pacejka lateral force
# ---------------------------------------------------------------------------
def _pacejka(alpha, mu, B, C, E, Fz, Fz0, eps):
    """
    Extended Pacejka magic formula for lateral force.
    Fy = mu * Fz * (1 + eps*Fz/Fz0) * sin(C * atan(B*alpha - E*(B*alpha - atan(B*alpha))))
    Uses am.atan (single-argument) throughout.
    """
    Ba = B * alpha
    return mu * Fz * (1.0 + eps * Fz / Fz0) * am.sin(
        C * am.atan(Ba - E * (Ba - am.atan(Ba)))
    )


# ---------------------------------------------------------------------------
# Helper: full double-track dynamics (arc-length domain)
# Returns tuple of 6 scaled derivatives: (dt/ds, dv/ds, dbeta/ds,
#                                          domega/ds, dn/ds, dxi/ds)
# ---------------------------------------------------------------------------
def _dynamics(q, u, kappa, mu_weights=None):
    """
    Compute arc-length derivatives of the scaled state vector.

    q          : [t_s, v_s, beta_s, omega_s, n_s, xi_s]  (scaled)
    u          : [delta_s, Fd_s, Fb_s, Gy_s]              (scaled)
    kappa      : track curvature [1/m]
    mu_weights : per-node Gaussian weights for variable friction (Berlin).
                 None → use constant mu_f / mu_r.
    """
    # Unscale states
    # State index: q[0]=t, q[1]=v, q[2]=beta, q[3]=omega_z, q[4]=n, q[5]=xi
    v       = S_v  * q[1]
    beta    = S_b  * q[2]
    omega_z = S_w  * q[3]
    n       = S_n  * q[4]
    xi      = S_xi * q[5]

    # Unscale controls
    delta   = S_d  * u[0]
    F_drive = S_Fd * u[1]
    F_brake = S_Fb * u[2]
    Gamma_y = S_Gy * u[3]

    # --- Longitudinal tire forces (distributed) ---
    # Front axle (split equally left/right)
    Fx_fl = 0.5 * k_drive * F_drive + 0.5 * k_brake * F_brake - 0.5 * fr * m * g * (lr / L)
    Fx_fr = 0.5 * k_drive * F_drive + 0.5 * k_brake * F_brake - 0.5 * fr * m * g * (lr / L)
    # Rear axle
    Fx_rl = 0.5 * (1.0 - k_drive) * F_drive + 0.5 * (1.0 - k_brake) * F_brake - 0.5 * fr * m * g * (lf / L)
    Fx_rr = 0.5 * (1.0 - k_drive) * F_drive + 0.5 * (1.0 - k_brake) * F_brake - 0.5 * fr * m * g * (lf / L)

    # --- Dynamic pressure ---
    q_dyn = 0.5 * rho * A * v * v

    # --- Approximate longitudinal acceleration for normal load calc ---
    ax_approx = (F_drive + F_brake - 0.5 * cd * rho * A * v * v - fr * m * g) / m

    # --- Normal loads (quasi-steady-state, including aero downforce) ---
    Fz_fl = m * g * lr / (2.0 * L) - h_cog / (2.0 * L) * m * ax_approx - k_roll * Gamma_y       + 0.5 * cL_f * q_dyn
    Fz_fr = m * g * lr / (2.0 * L) - h_cog / (2.0 * L) * m * ax_approx + k_roll * Gamma_y       + 0.5 * cL_f * q_dyn
    Fz_rl = m * g * lf / (2.0 * L) + h_cog / (2.0 * L) * m * ax_approx - (1.0 - k_roll) * Gamma_y + 0.5 * cL_r * q_dyn
    Fz_rr = m * g * lf / (2.0 * L) + h_cog / (2.0 * L) * m * ax_approx + (1.0 - k_roll) * Gamma_y + 0.5 * cL_r * q_dyn

    # --- Tire slip angles ---
    # Numerator / denominator split to use am.atan(ratio) — single argument
    v_cos_b = v * am.cos(beta)
    v_sin_b = v * am.sin(beta)

    # Front: alpha = delta - atan( (lf*omega_z + v*sin(beta)) / (v*cos(beta) ∓ 0.5*tw_f*omega_z) )
    num_f   = lf * omega_z + v_sin_b
    alpha_fl = delta - am.atan(num_f / (v_cos_b - 0.5 * tw_f * omega_z))
    alpha_fr = delta - am.atan(num_f / (v_cos_b + 0.5 * tw_f * omega_z))

    # Rear: alpha = atan( (lr*omega_z - v*sin(beta)) / (v*cos(beta) ∓ 0.5*tw_r*omega_z) )
    # Rear: alpha = atan( (lr*omega_z - v*sin(beta)) / (v*cos(beta) ∓ 0.5*tw_r*omega_z) )
    num_r   = lr * omega_z - v_sin_b
    alpha_rl = am.atan(num_r / (v_cos_b - 0.5 * tw_r * omega_z))
    alpha_rr = am.atan(num_r / (v_cos_b + 0.5 * tw_r * omega_z))

    # --- Lateral tire forces (Pacejka) — variable or constant friction ---
    if mu_weights is not None:
        mu_node = mu_eval(S_n * q[4], mu_weights, _mu_n_q, _mu_sigma, am.exp)
        mu_front = mu_node
        mu_rear  = mu_node
    else:
        mu_front = mu_f
        mu_rear  = mu_r

    Fy_fl = _pacejka(alpha_fl, mu_front, B_f, C_f, E_f, Fz_fl, Fz0_f, eps_f)
    Fy_fr = _pacejka(alpha_fr, mu_front, B_f, C_f, E_f, Fz_fr, Fz0_f, eps_f)
    Fy_rl = _pacejka(alpha_rl, mu_rear,  B_r, C_r, E_r, Fz_rl, Fz0_r, eps_r)
    Fy_rr = _pacejka(alpha_rr, mu_rear,  B_r, C_r, E_r, Fz_rr, Fz0_r, eps_r)
    Fx_F = Fx_fl + Fx_fr
    Fx_R = Fx_rl + Fx_rr
    Fy_F = Fy_fl + Fy_fr
    Fy_R = Fy_rl + Fy_rr

    # --- Aerodynamic drag ---
    F_drag = 0.5 * cd * rho * A * v * v

    # --- Equations of motion (time domain) ---
    cos_b = am.cos(beta)
    sin_b = am.sin(beta)
    cos_db = am.cos(delta - beta)
    sin_db = am.sin(delta - beta)

    # Longitudinal: dv/dt
    v_dot = (1.0 / m) * (
        Fx_R * cos_b
        + Fx_F * cos_db
        + Fy_R * sin_b
        - Fy_F * sin_db
        - F_drag * cos_b
    )

    # Lateral (sideslip): dbeta/dt
    beta_dot = -omega_z + (1.0 / (m * v)) * (
        -Fx_R * sin_b
        + Fx_F * sin_db
        + Fy_R * cos_b
        + Fy_F * cos_db
        + F_drag * sin_b
    )

    # Yaw: domega_z/dt
    omega_dot = (1.0 / Jzz) * (
        (Fx_rr - Fx_rl) * (tw_r / 2.0)                                          # rear longitudinal track moment
        - Fy_R * lr                                                               # rear lateral moment
        + ((Fx_fr - Fx_fl) * am.cos(delta) + (Fy_fl - Fy_fr) * am.sin(delta)) * (tw_f / 2.0)  # front track moment
        + Fy_F * lf                                                               # front lateral moment
    )

    # --- Slowness factor (arc-length to time conversion) ---
    # SF = (1 - n*kappa) / (v * cos(xi + beta))
    SF = (1.0 - n * kappa) / (v * am.cos(xi + beta))

    # --- Arc-length domain derivatives ---
    # dt/ds
    dt_ds     = SF / S_t

    # dv/ds
    dv_ds     = v_dot * SF / S_v

    # dbeta/ds
    dbeta_ds  = beta_dot * SF / S_b

    # domega_z/ds
    domega_ds = omega_dot * SF / S_w

    # dn/ds = v * sin(xi + beta) * SF
    dn_ds     = v * am.sin(xi + beta) * SF / S_n

    # dxi/ds = omega_z * SF - kappa
    dxi_ds    = (omega_z * SF - kappa) / S_xi

    return dt_ds, dv_ds, dbeta_ds, domega_ds, dn_ds, dxi_ds


# ---------------------------------------------------------------------------
# Helper: node-level constraint expressions (shared by collocation + node)
# Returns: Fz_fl, Fz_fr, Fz_rl, Fz_rr, Fx_fl, Fx_fr, Fx_rl, Fx_rr,
#          Fy_fl, Fy_fr, Fy_rl, Fy_rr, delta (physical)
# ---------------------------------------------------------------------------
def _node_quantities(q, u, mu_weights=None):
    """
    Compute all per-wheel forces from scaled (q, u).
    mu_weights: per-node Gaussian weights for variable friction (Berlin only).
    Returns extended tuple including mu_front, mu_rear for Kamm circle.
    """
    v       = S_v  * q[1]
    beta    = S_b  * q[2]
    omega_z = S_w  * q[3]

    delta   = S_d  * u[0]
    F_drive = S_Fd * u[1]
    F_brake = S_Fb * u[2]
    Gamma_y = S_Gy * u[3]

    # Longitudinal forces
    Fx_fl = 0.5 * k_drive * F_drive + 0.5 * k_brake * F_brake - 0.5 * fr * m * g * (lr / L)
    Fx_fr = 0.5 * k_drive * F_drive + 0.5 * k_brake * F_brake - 0.5 * fr * m * g * (lr / L)
    Fx_rl = 0.5 * (1.0 - k_drive) * F_drive + 0.5 * (1.0 - k_brake) * F_brake - 0.5 * fr * m * g * (lf / L)
    Fx_rr = 0.5 * (1.0 - k_drive) * F_drive + 0.5 * (1.0 - k_brake) * F_brake - 0.5 * fr * m * g * (lf / L)

    q_dyn = 0.5 * rho * A * v * v
    ax_approx = (F_drive + F_brake - 0.5 * cd * rho * A * v * v - fr * m * g) / m

    Fz_fl = m * g * lr / (2.0 * L) - h_cog / (2.0 * L) * m * ax_approx - k_roll * Gamma_y       + 0.5 * cL_f * q_dyn
    Fz_fr = m * g * lr / (2.0 * L) - h_cog / (2.0 * L) * m * ax_approx + k_roll * Gamma_y       + 0.5 * cL_f * q_dyn
    Fz_rl = m * g * lf / (2.0 * L) + h_cog / (2.0 * L) * m * ax_approx - (1.0 - k_roll) * Gamma_y + 0.5 * cL_r * q_dyn
    Fz_rr = m * g * lf / (2.0 * L) + h_cog / (2.0 * L) * m * ax_approx + (1.0 - k_roll) * Gamma_y + 0.5 * cL_r * q_dyn

    v_cos_b = v * am.cos(beta)
    v_sin_b = v * am.sin(beta)

    num_f = lf * omega_z + v_sin_b
    alpha_fl = delta - am.atan(num_f / (v_cos_b - 0.5 * tw_f * omega_z))
    alpha_fr = delta - am.atan(num_f / (v_cos_b + 0.5 * tw_f * omega_z))

    num_r = lr * omega_z - v_sin_b
    alpha_rl = am.atan(num_r / (v_cos_b - 0.5 * tw_r * omega_z))
    alpha_rr = am.atan(num_r / (v_cos_b + 0.5 * tw_r * omega_z))

    if mu_weights is not None:
        mu_node  = mu_eval(S_n * q[4], mu_weights, _mu_n_q, _mu_sigma, am.exp)
        mu_front = mu_node
        mu_rear  = mu_node
    else:
        mu_front = mu_f
        mu_rear  = mu_r

    Fy_fl = _pacejka(alpha_fl, mu_front, B_f, C_f, E_f, Fz_fl, Fz0_f, eps_f)
    Fy_fr = _pacejka(alpha_fr, mu_front, B_f, C_f, E_f, Fz_fr, Fz0_f, eps_f)
    Fy_rl = _pacejka(alpha_rl, mu_rear,  B_r, C_r, E_r, Fz_rl, Fz0_r, eps_r)
    Fy_rr = _pacejka(alpha_rr, mu_rear,  B_r, C_r, E_r, Fz_rr, Fz0_r, eps_r)

    return (Fz_fl, Fz_fr, Fz_rl, Fz_rr,
            Fx_fl, Fx_fr, Fx_rl, Fx_rr,
            Fy_fl, Fy_fr, Fy_rl, Fy_rr,
            delta, F_drive, F_brake, Gamma_y, v,
            mu_front, mu_rear)


# ===========================================================================
# Component 1: DoubleTrackCollocation
# ===========================================================================
class DoubleTrackCollocation(am.Component):
    """
    Trapezoidal collocation defect for the double-track model.

    Inputs : q1 (6), q2 (6), u1 (4), u2 (4)
    Data   : kappa1, kappa2  (track curvature at left/right node)
    Constant: ds             (arc-length step)
    Constraint: res (6)      (trapezoidal defect = 0)

    State index convention:
        q[0] = t_scaled      (time)
        q[1] = v_scaled      (speed)
        q[2] = beta_scaled   (sideslip angle)
        q[3] = omega_scaled  (yaw rate)
        q[4] = n_scaled      (lateral offset)
        q[5] = xi_scaled     (heading error)
    """

    def __init__(self, ds, n_gauss=0):
        super().__init__()
        self.add_constant("ds", value=ds)
        self.add_data("kappa1", value=0.0)
        self.add_data("kappa2", value=0.0)
        # Variable friction: n_gauss > 0 means Berlin track
        self._n_gauss = n_gauss
        if n_gauss > 0:
            self.add_data("mu_w1", shape=n_gauss)
            self.add_data("mu_w2", shape=n_gauss)
        self.add_input("q1", shape=6)
        self.add_input("q2", shape=6)
        self.add_input("u1", shape=4)
        self.add_input("u2", shape=4)
        # Equality defect constraint (lower=upper=0 by default)
        self.add_constraint("res", shape=6)

    def compute(self):
        q1 = self.inputs["q1"]
        q2 = self.inputs["q2"]
        u1 = self.inputs["u1"]
        u2 = self.inputs["u2"]
        ds_val  = self.constants["ds"]
        kappa1  = self.data["kappa1"]
        kappa2  = self.data["kappa2"]
        mu_w1 = self.data["mu_w1"] if self._n_gauss > 0 else None
        mu_w2 = self.data["mu_w2"] if self._n_gauss > 0 else None

        f1 = _dynamics(q1, u1, kappa1, mu_weights=mu_w1)
        f2 = _dynamics(q2, u2, kappa2, mu_weights=mu_w2)

        # Trapezoidal defect: q2 - q1 - 0.5*ds*(f1 + f2) = 0
        self.constraints["res"] = [
            q2[i] - q1[i] - 0.5 * ds_val * (f1[i] + f2[i])
            for i in range(6)
        ]


# ===========================================================================
# Component 2: NodeConstraints
# ===========================================================================
class NodeConstraints(am.Component):
    """
    Per-node inequality + equality constraints.

    Constraints:
        c_fl, c_fr, c_rl, c_rr  — Kamm circle utilisation (inequality <= 1)
        c_pow                    — engine power limit (inequality <= 1)
        c_excl                   — drive/brake mutual exclusion (inequality <= 1)
        c_gamma                  — lateral load transfer equilibrium (equality = 0)
    """

    def __init__(self, n_gauss=0):
        super().__init__()
        self._n_gauss = n_gauss
        if n_gauss > 0:
            self.add_data("mu_w", shape=n_gauss)
        self.add_input("q", shape=6)
        self.add_input("u", shape=4)

        # Kamm circle: (Fx^2 + Fy^2) / (mu*Fz)^2 <= 1
        self.add_constraint("c_fl",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_fr",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_rl",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_rr",  lower=float("-inf"), upper=1.0)
        # Power: v * F_drive / P_max <= 1
        self.add_constraint("c_pow", lower=float("-inf"), upper=1.0)
        # Mutual exclusion: F_drive * (-F_brake) / EPS_EXCL <= 1
        self.add_constraint("c_excl", lower=float("-inf"), upper=1.0)
        # Lateral load transfer equilibrium (equality)
        self.add_constraint("c_gamma")   # default lower=upper=0

    def compute(self):
        q = self.inputs["q"]
        u = self.inputs["u"]
        mu_w = self.data["mu_w"] if self._n_gauss > 0 else None

        (Fz_fl, Fz_fr, Fz_rl, Fz_rr,
         Fx_fl, Fx_fr, Fx_rl, Fx_rr,
         Fy_fl, Fy_fr, Fy_rl, Fy_rr,
         delta, F_drive, F_brake, Gamma_y, v,
         mu_front, mu_rear) = _node_quantities(q, u, mu_weights=mu_w)

        # --- Kamm circle (normalised by (mu*Fz)^2) ---
        self.constraints["c_fl"] = (Fx_fl**2 + Fy_fl**2) / (mu_front * Fz_fl)**2
        self.constraints["c_fr"] = (Fx_fr**2 + Fy_fr**2) / (mu_front * Fz_fr)**2
        self.constraints["c_rl"] = (Fx_rl**2 + Fy_rl**2) / (mu_rear  * Fz_rl)**2
        self.constraints["c_rr"] = (Fx_rr**2 + Fy_rr**2) / (mu_rear  * Fz_rr)**2

        # --- Power limit ---
        self.constraints["c_pow"] = v * F_drive / P_max

        # --- Drive/brake mutual exclusion ---
        self.constraints["c_excl"] = F_drive * (-F_brake) / EPS_EXCL

        # --- Lateral load transfer equilibrium (Christ eq. 11) ---
        # Gamma_y = (h_cog / tw_bar) * (Fy_R + Fx_F*sin(delta) + Fy_F*cos(delta))
        Fy_R = Fy_rl + Fy_rr
        Fx_F = Fx_fl + Fx_fr
        Fy_F = Fy_fl + Fy_fr
        Gamma_y_eq = (h_cog / tw_bar) * (
            Fy_R
            + Fx_F * am.sin(delta)
            + Fy_F * am.cos(delta)
        )
        self.constraints["c_gamma"] = Gamma_y - Gamma_y_eq


# ===========================================================================
# Component 3: LapTimeObjective
# ===========================================================================
class LapTimeObjective(am.Component):
    """Minimise the final time (= lap time)."""

    def __init__(self):
        super().__init__()
        self.add_input("t_final")
        self.add_objective("obj")

    def compute(self):
        self.objective["obj"] = self.inputs["t_final"]


# ===========================================================================
# Component 4: SteeringSmoothing
# ===========================================================================
class SteeringSmoothing(am.Component):
    """Regularisation: penalise steering rate between adjacent nodes."""

    def __init__(self):
        super().__init__()
        self.add_input("delta_left")
        self.add_input("delta_right")
        self.add_objective("reg")

    def compute(self):
        diff = self.inputs["delta_right"] - self.inputs["delta_left"]
        self.objective["reg"] = EPS_DELTA * diff * diff


# ===========================================================================
# Component 4b: LongitudinalSmoothing  (r_F term)
# ===========================================================================
class LongitudinalSmoothing(am.Component):
    """Regularisation: penalise net longitudinal force rate between adjacent nodes.
    reg = EPS_FORCE * (F*_{k+1} - F*_k)^2  where F* = F_drive + F_brake (scaled sum).
    """

    def __init__(self):
        super().__init__()
        # Each input is the scaled net force at one collocation end
        self.add_input("fnet_left")
        self.add_input("fnet_right")
        self.add_objective("reg")

    def compute(self):
        diff = self.inputs["fnet_right"] - self.inputs["fnet_left"]
        self.objective["reg"] = EPS_FORCE * diff * diff


# ===========================================================================
# Component 5: InitialTime
# ===========================================================================
class InitialTime(am.Component):
    """Force t(s=0) = 0 via equality constraint."""

    def __init__(self):
        super().__init__()
        self.add_input("t")
        self.add_constraint("res", shape=1)

    def compute(self):
        self.constraints["res"] = [self.inputs["t"]]


# ===========================================================================
# Model assembly
# ===========================================================================
def create_double_track_model(module_name="double_track_mod",
                               num_intervals=100,
                               ds=1.0,
                               n_gauss=0):
    """
    Assemble the full double-track lap time optimisation model.

    Parameters
    ----------
    module_name   : C++ module name
    num_intervals : number of collocation intervals (= number of nodes - 1)
    ds            : arc-length step [m]
    n_gauss       : number of Gaussian basis functions for variable friction.
                    0 = constant mu (non-Berlin tracks).
    """
    n_states   = 6
    n_controls = 4
    num_nodes  = num_intervals + 1

    model = am.Model(module_name)

    # --- Add component groups ---
    model.add_component("colloc",   num_intervals, DoubleTrackCollocation(ds, n_gauss=n_gauss))
    model.add_component("nc",       num_nodes,     NodeConstraints(n_gauss=n_gauss))
    model.add_component("ic",       1,             InitialTime())
    model.add_component("obj",      1,             LapTimeObjective())
    model.add_component("smooth",   num_intervals, SteeringSmoothing())
    model.add_component("fsmooth",  num_intervals, LongitudinalSmoothing())

    # --- Interior continuity: q2[k] = q1[k+1], u2[k] = u1[k+1] ---
    for i in range(n_states):
        model.link(f"colloc.q2[:{num_intervals-1}, {i}]",
                   f"colloc.q1[1:, {i}]")
    for i in range(n_controls):
        model.link(f"colloc.u2[:{num_intervals-1}, {i}]",
                   f"colloc.u1[1:, {i}]")

    # --- Cyclic BCs: all states except t (index 0), and all controls ---
    for i in [1, 2, 3, 4, 5]:   # v, beta, omega_z, n, xi
        model.link(f"colloc.q2[{num_intervals-1}, {i}]",
                   f"colloc.q1[0, {i}]")
    for i in range(n_controls):
        model.link(f"colloc.u2[{num_intervals-1}, {i}]",
                   f"colloc.u1[0, {i}]")

    # --- Initial time = 0 ---
    model.link("colloc.q1[0, 0]", "ic.t[0]")

    # --- Final time -> objective ---
    model.link(f"colloc.q2[{num_intervals-1}, 0]", "obj.t_final[0]")

    # --- Steering smoothness: delta is control index 0 ---
    model.link("colloc.u1[:, 0]", "smooth.delta_left")
    model.link("colloc.u2[:, 0]", "smooth.delta_right")

    # --- Net longitudinal force smoothness: F* = F_drive(idx1) + F_brake(idx2) ---
    # We link the scaled sum directly: u1[:,1] + u1[:,2] and u2[:,1] + u2[:,2]
    # Since amigo doesn't support arithmetic in link(), we pass each end separately
    # and compute the sum inside LongitudinalSmoothing via separate inputs.
    # Simplest: link u1[:,1] as proxy (F_drive dominates; F_brake is separate sign).
    # Full approach: add a SumComponent. For now use F_drive scaled as proxy.
    model.link("colloc.u1[:, 1]", "fsmooth.fnet_left")
    model.link("colloc.u2[:, 1]", "fsmooth.fnet_right")

    # --- Node constraints at all N+1 nodes ---
    # First N nodes from q1 / u1
    for i in range(n_states):
        model.link(f"colloc.q1[:, {i}]", f"nc.q[:{num_intervals}, {i}]")
    for i in range(n_controls):
        model.link(f"colloc.u1[:, {i}]", f"nc.u[:{num_intervals}, {i}]")
    # Last node from q2[N-1] / u2[N-1]
    for i in range(n_states):
        model.link(f"colloc.q2[{num_intervals-1}, {i}]",
                   f"nc.q[{num_intervals}, {i}]")
    for i in range(n_controls):
        model.link(f"colloc.u2[{num_intervals-1}, {i}]",
                   f"nc.u[{num_intervals}, {i}]")

    return model


# ===========================================================================
# CLI argument parsing
# ===========================================================================
parser = argparse.ArgumentParser(
    description="Double-track minimum lap time optimisation (Christ et al. 2021)"
)
parser.add_argument("--build",     action="store_true",
                    help="Compile the C++ module before optimising")
parser.add_argument("--track",     choices=["oval", "berlin", "monza", "monaco"], default="oval",
                    help="Track to optimise on (default: oval)")
parser.add_argument("--intervals", type=int, default=100,
                    help="Number of collocation intervals (default: 100; use 300 for final runs)")
args = parser.parse_args()

# Per-track time scaling: S_t ≈ track_length / v_max (minimum lap time estimate)
# This ensures the scaled time variable t/S_t is O(1) for each track
_track_st = {"oval": 30.0, "berlin": 60.0, "monza": 150.0, "monaco": 80.0}
S_t = _track_st[args.track]
scaling["t"] = S_t

num_intervals = args.intervals
num_nodes     = num_intervals + 1

# ===========================================================================
# Load track
# ===========================================================================
if args.track == "berlin":
    track = berlin_2018(num_nodes, s_smooth=0.1)
elif args.track == "monza":
    track = monza(num_nodes, s_smooth=0.5, half_width=6.0)
elif args.track == "monaco":
    track = monaco(num_nodes, s_smooth=0.3, half_width=4.5)
else:
    track = oval_dymos(num_nodes)

s_final    = track.s_total
s_nodes    = track.s
kappa_nodes = track.kappa
ds         = s_final / num_intervals

# --- Variable friction setup (Berlin only) ---
if args.track == "berlin":
    _mu_weights, _mu_n_q, _mu_sigma = fit_weights(track)
    _n_gauss = _mu_weights.shape[1]
    print(f"Variable friction: {_n_gauss} Gaussian basis functions per node")
else:
    _n_gauss = 0
    print("Variable friction: disabled (constant mu)")

print(f"Track      : {track.name}")
print(f"Length     : {s_final:.2f} m")
print(f"Intervals  : {num_intervals},  ds = {ds:.3f} m")
print(f"Curvature  : [{kappa_nodes.min():.4f}, {kappa_nodes.max():.4f}] 1/m")

# ===========================================================================
# Build / initialise model
# ===========================================================================
model = create_double_track_model(
    module_name=f"double_track_mod_{args.track}",
    num_intervals=num_intervals,
    ds=ds,
    n_gauss=_n_gauss,
)

if args.build:
    model.build_module(source_dir=Path(__file__).resolve().parent)

model.initialize(order_type=am.OrderingType.NESTED_DISSECTION)
print(f"Variables  : {model.num_variables}")
print(f"Constraints: {model.num_constraints}")

# ===========================================================================
# Set curvature data
# ===========================================================================
data = model.get_data_vector()
for i in range(num_intervals):
    data[f"colloc.kappa1[{i}]"] = kappa_nodes[i]
    data[f"colloc.kappa2[{i}]"] = kappa_nodes[i + 1]
    # Variable friction weights for Berlin
    if _use_variable_mu:
        data[f"colloc.mu_w1[{i}]"] = _mu_weights[i]
        data[f"colloc.mu_w2[{i}]"] = _mu_weights[i + 1]

# Node constraint friction weights (all N+1 nodes)
if _use_variable_mu:
    for i in range(num_nodes):
        data[f"nc.mu_w[{i}]"] = _mu_weights[i]

# --- Set per-node friction weights (Berlin only) ---
if _n_gauss > 0:
    for i in range(num_intervals):
        for q in range(_n_gauss):
            data[f"colloc.mu_w1[{i}, {q}]"] = _mu_weights[i,     q]
            data[f"colloc.mu_w2[{i}, {q}]"] = _mu_weights[i + 1, q]
    for i in range(num_nodes):
        for q in range(_n_gauss):
            data[f"nc.mu_w[{i}, {q}]"] = _mu_weights[i, q]

# ===========================================================================
# Initial guess
# ===========================================================================
x = model.create_vector()
x[:] = 0.0

# ===========================================================================
# Initial guess — use warm-start file if available, else cold start
# ===========================================================================
x = model.create_vector()
x[:] = 0.0

warm_file = Path(__file__).resolve().parent / f"warmstart_{args.track}_{num_intervals}.npz"

# Look for any warm-start at lower resolution to bootstrap from
warm_source = None
if warm_file.exists():
    warm_source = warm_file
else:
    # Find the highest-resolution warm-start below current num_intervals
    candidates = sorted(
        Path(__file__).resolve().parent.glob(f"warmstart_{args.track}_*.npz"),
        key=lambda p: int(p.stem.split("_")[-1])
    )
    if candidates:
        warm_source = candidates[-1]  # highest resolution available

if warm_source is not None:
    print(f"Loading warm-start from {warm_source.name} ...")
    ws = np.load(warm_source)
    s_ws = ws["s_nodes"]  # shape (N_ws+1,) — full node grid
    for state_idx in range(6):
        q_ws = ws[f"q_state_{state_idx}"]  # shape (N_ws+1,)
        x[f"colloc.q1[:, {state_idx}]"] = np.interp(s_nodes[:num_intervals], s_ws, q_ws)
        x[f"colloc.q2[:, {state_idx}]"] = np.interp(s_nodes[1:],             s_ws, q_ws)
    for ctrl_idx in range(4):
        u_ws = ws[f"u_ctrl_{ctrl_idx}"]  # shape (N_ws+1,)
        x[f"colloc.u1[:, {ctrl_idx}]"] = np.interp(s_nodes[:num_intervals], s_ws, u_ws)
        x[f"colloc.u2[:, {ctrl_idx}]"] = np.interp(s_nodes[1:],             s_ws, u_ws)
    V_init = float(ws["v_mean"])
    t_est  = float(ws["t_lap"])
    print(f"Warm-start: lap={t_est:.2f} s, v_mean={V_init:.1f} m/s")
else:
    V_init = 20.0
    t_est  = s_final / V_init
    x["colloc.q1[:, 0]"] = (
        np.linspace(0.0, t_est * (num_intervals - 1) / num_intervals, num_intervals) / S_t
    )
    x["colloc.q2[:, 0]"] = (
        np.linspace(t_est / num_intervals, t_est, num_intervals) / S_t
    )
    x["colloc.q1[:, 1]"] = V_init / S_v
    x["colloc.q2[:, 1]"] = V_init / S_v
    x["colloc.u1[:, 1]"] = 0.1 * F_drive_max / S_Fd
    x["colloc.u2[:, 1]"] = 0.1 * F_drive_max / S_Fd

# ===========================================================================
# Bounds
# ===========================================================================
lower = model.create_vector()
upper = model.create_vector()

# Default: unbounded
for end in ["1", "2"]:
    lower[f"colloc.q{end}"] = -float("inf")
    upper[f"colloc.q{end}"] =  float("inf")
    lower[f"colloc.u{end}"] = -float("inf")
    upper[f"colloc.u{end}"] =  float("inf")

# Linked auxiliary inputs: set unbounded so link() merges correctly
for name in ["obj.t_final", "ic.t",
             "nc.q", "nc.u",
             "smooth.delta_left", "smooth.delta_right",
             "fsmooth.fnet_left", "fsmooth.fnet_right",
             ]:
    lower[name] = -float("inf")
    upper[name] =  float("inf")

# --- Speed: v in [1.0, v_max] ---
for end in ["1", "2"]:
    lower[f"colloc.q{end}[:, 1]"] = 1.0 / S_v
    upper[f"colloc.q{end}[:, 1]"] = v_max / S_v

# --- Sideslip: beta in [-pi/2, pi/2] ---
for end in ["1", "2"]:
    lower[f"colloc.q{end}[:, 2]"] = -(np.pi / 2.0) / S_b
    upper[f"colloc.q{end}[:, 2]"] =  (np.pi / 2.0) / S_b

# --- Yaw rate: omega_z in [-2, 2] rad/s ---
for end in ["1", "2"]:
    lower[f"colloc.q{end}[:, 3]"] = -2.0 / S_w
    upper[f"colloc.q{end}[:, 3]"] =  2.0 / S_w

# --- Heading error: xi in [-pi/2, pi/2] ---
for end in ["1", "2"]:
    lower[f"colloc.q{end}[:, 5]"] = -(np.pi / 2.0) / S_xi
    upper[f"colloc.q{end}[:, 5]"] =  (np.pi / 2.0) / S_xi

# --- Steering: delta in [-delta_max, delta_max] ---
for end in ["1", "2"]:
    lower[f"colloc.u{end}[:, 0]"] = -delta_max_v / S_d
    upper[f"colloc.u{end}[:, 0]"] =  delta_max_v / S_d

# --- Drive force: F_drive in [0, F_drive_max] ---
for end in ["1", "2"]:
    lower[f"colloc.u{end}[:, 1]"] = 0.0
    upper[f"colloc.u{end}[:, 1]"] = F_drive_max / S_Fd

# --- Brake force: F_brake in [F_brake_min, 0] ---
for end in ["1", "2"]:
    lower[f"colloc.u{end}[:, 2]"] = F_brake_min / S_Fb
    upper[f"colloc.u{end}[:, 2]"] = 0.0

# --- Roll moment: Gamma_y in [-5000, 5000] N ---
for end in ["1", "2"]:
    lower[f"colloc.u{end}[:, 3]"] = -5000.0 / S_Gy
    upper[f"colloc.u{end}[:, 3]"] =  5000.0 / S_Gy

# --- Lateral offset n: track width + singularity avoidance ---
kappa_margin = 0.9   # stay away from 1/(kappa*n) = 1 singularity

def _apply_n_bounds(lower_vec, upper_vec, end_str, w_right_arr, w_left_arr, kappa_arr):
    """Apply track-width (with b_veh/2 margin) and singularity bounds on n."""
    half_bveh = b_veh / 2.0
    n_lo = -(w_right_arr - half_bveh) / S_n
    n_hi =  (w_left_arr  - half_bveh) / S_n
    for i in range(len(kappa_arr)):
        k = kappa_arr[i]
        if abs(k) > 1e-6:
            n_sing = kappa_margin / (k * S_n)
            if k > 0:
                n_hi[i] = min(n_hi[i], n_sing)
            else:
                n_lo[i] = max(n_lo[i], n_sing)
    lower_vec[f"colloc.q{end_str}[:, 4]"] = n_lo
    upper_vec[f"colloc.q{end_str}[:, 4]"] = n_hi

_apply_n_bounds(lower, upper, "1",
                track.w_right[:num_intervals],
                track.w_left[:num_intervals],
                kappa_nodes[:num_intervals])
_apply_n_bounds(lower, upper, "2",
                track.w_right[1:],
                track.w_left[1:],
                kappa_nodes[1:])

# Also apply to nc.q (last node is linked to colloc.q2[N-1])
lower["nc.q[:, 1]"] = 1.0 / S_v
upper["nc.q[:, 1]"] = v_max / S_v
lower["nc.q[:, 2]"] = -(np.pi / 2.0) / S_b
upper["nc.q[:, 2]"] =  (np.pi / 2.0) / S_b
lower["nc.q[:, 3]"] = -2.0 / S_w
upper["nc.q[:, 3]"] =  2.0 / S_w
lower["nc.q[:, 5]"] = -(np.pi / 2.0) / S_xi
upper["nc.q[:, 5]"] =  (np.pi / 2.0) / S_xi
lower["nc.u[:, 0]"] = -delta_max_v / S_d
upper["nc.u[:, 0]"] =  delta_max_v / S_d
lower["nc.u[:, 1]"] = 0.0
upper["nc.u[:, 1]"] = F_drive_max / S_Fd
lower["nc.u[:, 2]"] = F_brake_min / S_Fb
upper["nc.u[:, 2]"] = 0.0
lower["nc.u[:, 3]"] = -5000.0 / S_Gy
upper["nc.u[:, 3]"] =  5000.0 / S_Gy

nc_n_lo = -(track.w_right - b_veh / 2.0) / S_n
nc_n_hi =  (track.w_left  - b_veh / 2.0) / S_n
for i in range(num_nodes):
    k = kappa_nodes[i]
    if abs(k) > 1e-6:
        n_sing = kappa_margin / (k * S_n)
        if k > 0:
            nc_n_hi[i] = min(nc_n_hi[i], n_sing)
        else:
            nc_n_lo[i] = max(nc_n_lo[i], n_sing)
lower["nc.q[:, 4]"] = nc_n_lo
upper["nc.q[:, 4]"] = nc_n_hi

# ===========================================================================
# Optimise
# ===========================================================================
opt = am.Optimizer(model, x, lower=lower, upper=upper, solver="mumps")

print(f"\nOptimising (V_init={V_init:.0f} m/s, t_est={t_est:.1f} s) ...")
opt_data = opt.optimize({
    "initial_barrier_param":      0.1,
    "max_iterations":             500,
    "max_line_search_iterations":  40,
    "convergence_tolerance":      1e-3,
    "init_least_squares_multipliers": False,
    "barrier_strategy":           "monotone",
    "filter_line_search":         True,
    "second_order_correction":    True,
    "verbose_barrier":            False,
})

# ===========================================================================
# Extract solution
# ===========================================================================
# Build full node trajectory: N+1 rows, 6 state columns
q_traj = np.vstack([
    np.array(x["colloc.q1[0]"]).reshape(1, 6),
    np.array(x["colloc.q2"])
])
u_traj = np.vstack([
    np.array(x["colloc.u1[0]"]).reshape(1, 4),
    np.array(x["colloc.u2"])
])

# Unscale
t_sol     = q_traj[:, 0] * S_t
v_sol     = q_traj[:, 1] * S_v
beta_sol  = q_traj[:, 2] * S_b
omega_sol = q_traj[:, 3] * S_w
n_sol     = q_traj[:, 4] * S_n
xi_sol    = q_traj[:, 5] * S_xi

delta_sol   = u_traj[:, 0] * S_d
Fd_sol      = u_traj[:, 1] * S_Fd
Fb_sol      = u_traj[:, 2] * S_Fb
Gamma_sol   = u_traj[:, 3] * S_Gy

# Save warm-start file for use at higher resolution
if opt_data["converged"]:
    save_dict = {"s_nodes": s_nodes, "t_lap": t_sol[-1], "v_mean": v_sol.mean()}
    for i in range(6):
        save_dict[f"q_state_{i}"] = q_traj[:, i]
    for i in range(4):
        save_dict[f"u_ctrl_{i}"] = u_traj[:, i]
    np.savez(warm_file, **save_dict)
    print(f"Saved warm-start to {warm_file.name}")

# ===========================================================================
# Print results
# ===========================================================================
print(f"\n{'='*55}")
print(f"Converged  : {opt_data['converged']}")
print(f"Iterations : {len(opt_data['iterations'])}")
print(f"Lap time   : {t_sol[-1]:.4f} s")
print(f"Speed      : [{v_sol.min():.2f}, {v_sol.max():.2f}] m/s")
print(f"Lat. offset: [{n_sol.min():.3f}, {n_sol.max():.3f}] m")
print(f"Sideslip   : [{np.degrees(beta_sol.min()):.2f}, {np.degrees(beta_sol.max()):.2f}] deg")
print(f"Steering   : [{np.degrees(delta_sol.min()):.2f}, {np.degrees(delta_sol.max()):.2f}] deg")
print(f"F_drive    : [{Fd_sol.min():.1f}, {Fd_sol.max():.1f}] N")
print(f"F_brake    : [{Fb_sol.min():.1f}, {Fb_sol.max():.1f}] N")

print(f"\nPeriodicity check (start vs end):")
for name, vals in [("v",     v_sol),
                   ("beta",  beta_sol),
                   ("omega", omega_sol),
                   ("n",     n_sol),
                   ("xi",    xi_sol)]:
    print(f"  {name:6s}: {vals[0]:.6f}  vs  {vals[-1]:.6f}  (diff={abs(vals[0]-vals[-1]):.2e})")

# Constraint values — must use gradient of Lagrangian, NOT x["nc.c_fl"]
# (x stores Lagrange multipliers; gradient stores actual constraint values)
g_vec = model.create_vector()
model.problem.gradient(1.0, x.get_vector(), g_vec.get_vector())
c_fl_sol   = np.array(g_vec["nc.c_fl"])
c_fr_sol   = np.array(g_vec["nc.c_fr"])
c_rl_sol   = np.array(g_vec["nc.c_rl"])
c_rr_sol   = np.array(g_vec["nc.c_rr"])
c_pow_sol  = np.array(g_vec["nc.c_pow"])
c_excl_sol = np.array(g_vec["nc.c_excl"])
c_gamma_sol = np.array(g_vec["nc.c_gamma"])

print(f"\nConstraint maxima (should be <= 1, gamma should be ~0):")
for name, vals in [("Kamm FL",  c_fl_sol),
                   ("Kamm FR",  c_fr_sol),
                   ("Kamm RL",  c_rl_sol),
                   ("Kamm RR",  c_rr_sol),
                   ("Power",    c_pow_sol),
                   ("Excl",     c_excl_sol)]:
    print(f"  {name:10s}: {vals.max():.4f}")
print(f"  {'Gamma eq':10s}: max_abs={np.abs(c_gamma_sol).max():.2e}")
print(f"{'='*55}")

# Save optimisation history into a track-specific output folder
out_dir = Path(__file__).resolve().parent / f"results_{args.track}_{num_intervals}"
out_dir.mkdir(exist_ok=True)
print(f"Saving results to {out_dir.name}/")

with open(out_dir / "double_track_opt_data.json", "w") as fp:
    json.dump(opt_data, fp, indent=2)

# ===========================================================================
# Plotting helpers
# ===========================================================================
def build_track_edges(x_c, y_c, s_c, w_right, w_left):
    """Compute left/right track boundary coordinates."""
    dx = np.gradient(x_c, s_c)
    dy = np.gradient(y_c, s_c)
    mag = np.sqrt(dx**2 + dy**2)
    mag = np.where(mag < 1e-12, 1e-12, mag)
    nx, ny = -dy / mag, dx / mag
    return (x_c + w_left  * nx, y_c + w_left  * ny,
            x_c - w_right * nx, y_c - w_right * ny)


def racing_line_xy(s_sol, n_sol, s_c, x_c, y_c):
    """Map (s, n) curvilinear coordinates back to Cartesian."""
    xc = np.interp(s_sol, s_c, x_c)
    yc = np.interp(s_sol, s_c, y_c)
    dx = np.gradient(xc, s_sol)
    dy = np.gradient(yc, s_sol)
    mag = np.sqrt(dx**2 + dy**2)
    mag = np.where(mag < 1e-12, 1e-12, mag)
    return xc + n_sol * (-dy / mag), yc + n_sol * (dx / mag)


try:
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize

    x_left, y_left, x_right, y_right = build_track_edges(
        track.raw_x, track.raw_y, track.raw_s,
        track.raw_w_right, track.raw_w_left
    )

    # Interpolate solution onto a fine arc-length grid for smooth plots
    s_fine   = np.linspace(0.0, s_final, 800)
    v_fine   = np.interp(s_fine, s_nodes, v_sol)
    n_fine   = np.interp(s_fine, s_nodes, n_sol)
    Fd_fine  = np.interp(s_fine, s_nodes, Fd_sol)
    Fb_fine  = np.interp(s_fine, s_nodes, Fb_sol)
    d_fine   = np.interp(s_fine, s_nodes, delta_sol)

    x_race, y_race = racing_line_xy(
        s_fine, n_fine, track.raw_s, track.raw_x, track.raw_y
    )

    # -----------------------------------------------------------------------
    # Plot 1: Racing line coloured by velocity
    # -----------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(13, 10))
    ax1.fill(
        np.append(x_left, x_right[::-1]),
        np.append(y_left, y_right[::-1]),
        color="0.92", zorder=0
    )
    ax1.plot(x_left,  y_left,  "k-", lw=1, alpha=0.6)
    ax1.plot(x_right, y_right, "k-", lw=1, alpha=0.6)

    pts  = np.column_stack([x_race, y_race]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    lc   = LineCollection(segs, cmap="viridis",
                          norm=Normalize(v_fine.min(), v_fine.max()),
                          lw=3, zorder=5)
    lc.set_array(v_fine)
    ax1.add_collection(lc)
    plt.colorbar(lc, ax=ax1, label="Speed (m/s)", shrink=0.8)
    ax1.set(xlabel="x (m)", ylabel="y (m)",
            title=f"{track.name} — lap time {t_sol[-1]:.2f} s",
            aspect="equal")
    ax1.autoscale_view()
    ax1.grid(True, alpha=0.2)
    fig1.tight_layout()
    fig1.savefig(out_dir / "racing_line_velocity.png", dpi=150)
    print("Saved racing_line_velocity.png")

    # -----------------------------------------------------------------------
    # Plot 1b: Racing line coloured by thrust (F_drive + F_brake net)
    # -----------------------------------------------------------------------
    thrust_fine = Fd_fine + Fb_fine  # net longitudinal force
    fig1b, ax1b = plt.subplots(figsize=(13, 10))
    ax1b.fill(
        np.append(x_left, x_right[::-1]),
        np.append(y_left, y_right[::-1]),
        color="0.92", zorder=0
    )
    ax1b.plot(x_left,  y_left,  "k-", lw=1, alpha=0.6)
    ax1b.plot(x_right, y_right, "k-", lw=1, alpha=0.6)
    pts_t  = np.column_stack([x_race, y_race]).reshape(-1, 1, 2)
    segs_t = np.concatenate([pts_t[:-1], pts_t[1:]], axis=1)
    t_max  = max(abs(thrust_fine.min()), abs(thrust_fine.max()))
    lc_t   = LineCollection(segs_t, cmap="RdYlGn",
                            norm=Normalize(-t_max, t_max),
                            lw=3, zorder=5)
    lc_t.set_array(thrust_fine)
    ax1b.add_collection(lc_t)
    plt.colorbar(lc_t, ax=ax1b, label="Net force (N)  [green=drive, red=brake]", shrink=0.8)
    ax1b.set(xlabel="x (m)", ylabel="y (m)",
             title=f"{track.name} — Thrust/Brake map",
             aspect="equal")
    ax1b.autoscale_view()
    ax1b.grid(True, alpha=0.2)
    fig1b.tight_layout()
    fig1b.savefig(out_dir / "racing_line_thrust.png", dpi=150)
    print("Saved racing_line_thrust.png")

    # -----------------------------------------------------------------------
    # Plot 1c: Racing line coloured by steering angle
    # -----------------------------------------------------------------------
    fig1c, ax1c = plt.subplots(figsize=(13, 10))
    ax1c.fill(
        np.append(x_left, x_right[::-1]),
        np.append(y_left, y_right[::-1]),
        color="0.92", zorder=0
    )
    ax1c.plot(x_left,  y_left,  "k-", lw=1, alpha=0.6)
    ax1c.plot(x_right, y_right, "k-", lw=1, alpha=0.6)
    d_deg_fine = np.degrees(d_fine)
    pts_d  = np.column_stack([x_race, y_race]).reshape(-1, 1, 2)
    segs_d = np.concatenate([pts_d[:-1], pts_d[1:]], axis=1)
    d_max  = max(abs(d_deg_fine.min()), abs(d_deg_fine.max()))
    lc_d   = LineCollection(segs_d, cmap="coolwarm",
                            norm=Normalize(-d_max, d_max),
                            lw=3, zorder=5)
    lc_d.set_array(d_deg_fine)
    ax1c.add_collection(lc_d)
    plt.colorbar(lc_d, ax=ax1c, label="Steering angle δ (deg)", shrink=0.8)
    ax1c.set(xlabel="x (m)", ylabel="y (m)",
             title=f"{track.name} — Steering map",
             aspect="equal")
    ax1c.autoscale_view()
    ax1c.grid(True, alpha=0.2)
    fig1c.tight_layout()
    fig1c.savefig(out_dir / "racing_line_steering.png", dpi=150)
    print("Saved racing_line_steering.png")

    # -----------------------------------------------------------------------
    # Plot 2: Telemetry
    # -----------------------------------------------------------------------
    fig2, axes = plt.subplots(6, 1, figsize=(14, 16), sharex=True)

    axes[0].plot(s_nodes, v_sol,   "b-", lw=1.5)
    axes[0].set_ylabel("v (m/s)")
    axes[0].set_title(f"{track.name} — Double-track telemetry")

    axes[1].plot(s_nodes, n_sol,   "r-", lw=1.5, label="n")
    axes[1].plot(s_nodes,  track.w_left,  "k--", alpha=0.35, label="left wall")
    axes[1].plot(s_nodes, -track.w_right, "k--", alpha=0.35, label="right wall")
    axes[1].set_ylabel("n (m)")
    axes[1].legend(fontsize=7, loc="upper right")

    axes[2].plot(s_nodes, np.degrees(beta_sol),  "g-",  lw=1.5, label="beta")
    axes[2].plot(s_nodes, np.degrees(delta_sol), "m--", lw=1.2, label="delta")
    axes[2].set_ylabel("angle (deg)")
    axes[2].legend(fontsize=7, loc="upper right")

    axes[3].plot(s_nodes, Fd_sol, "g-",  lw=1.5, label="F_drive")
    axes[3].plot(s_nodes, Fb_sol, "r-",  lw=1.5, label="F_brake")
    axes[3].axhline(0, color="k", alpha=0.2)
    axes[3].set_ylabel("Force (N)")
    axes[3].legend(fontsize=7, loc="upper right")

    axes[4].plot(s_nodes, Gamma_sol, "c-", lw=1.5)
    axes[4].axhline(0, color="k", alpha=0.2)
    axes[4].set_ylabel("Gamma_y (N)")

    axes[5].plot(s_nodes, c_fl_sol,  label="FL", alpha=0.7)
    axes[5].plot(s_nodes, c_fr_sol,  label="FR", alpha=0.7)
    axes[5].plot(s_nodes, c_rl_sol,  label="RL", alpha=0.7)
    axes[5].plot(s_nodes, c_rr_sol,  label="RR", alpha=0.7)
    axes[5].plot(s_nodes, c_pow_sol, "k-", label="power", lw=1.5, alpha=0.8)
    axes[5].axhline(1.0, color="r", ls="--", lw=1.5, label="limit")
    axes[5].set_ylabel("constraint")
    axes[5].set_xlabel("s (m)")
    axes[5].legend(loc="upper right", fontsize=7, ncol=3)

    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(out_dir / "telemetry.png", dpi=150)
    print("Saved telemetry.png")

    # -----------------------------------------------------------------------
    # Plot 3: Kamm circle utilisation (scatter per wheel)
    # -----------------------------------------------------------------------
    fig3, axes3 = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    for ax, vals, title in zip(
        axes3.flat,
        [c_fl_sol, c_fr_sol, c_rl_sol, c_rr_sol],
        ["Front-Left", "Front-Right", "Rear-Left", "Rear-Right"]
    ):
        sc = ax.scatter(s_nodes, vals, c=vals, cmap="RdYlGn_r",
                        vmin=0.0, vmax=1.0, s=4)
        ax.axhline(1.0, color="r", ls="--", lw=1.2)
        ax.set_title(title)
        ax.set_ylabel("Kamm utilisation")
        ax.grid(True, alpha=0.3)
    plt.colorbar(sc, ax=axes3.flat[-1], label="utilisation")
    fig3.suptitle(f"{track.name} — Kamm circle utilisation")
    fig3.tight_layout()
    fig3.savefig(out_dir / "kamm_utilization.png", dpi=150)
    print("Saved kamm_utilization.png")

    # -----------------------------------------------------------------------
    # Plot 4: Convergence history
    # -----------------------------------------------------------------------
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    residuals = [it["residual"] for it in opt_data["iterations"]]
    ax4.semilogy(residuals, marker="o", ms=3, lw=2.0, clip_on=False)
    ax4.set(xlabel="Iteration", ylabel="KKT residual norm",
            title="Optimiser convergence")
    ax4.grid(True, which="both", alpha=0.3)
    fig4.tight_layout()
    fig4.savefig(out_dir / "convergence.png", dpi=150)
    print("Saved convergence.png")

    plt.show()

except Exception as exc:
    import traceback
    print(f"\nCould not create plots: {exc}")
    traceback.print_exc()
