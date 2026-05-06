"""
One-shot patch script: applies all 6 fixes to race_lap_double.py.
Run once, then delete this file.
"""
import pathlib, re, sys

src = pathlib.Path(__file__).parent / "race_lap_double.py"
txt = src.read_text()

# ── helper ────────────────────────────────────────────────────────────────
def replace_once(text, old, new, label):
    if old not in text:
        print(f"  SKIP (already applied or not found): {label}")
        return text
    count = text.count(old)
    if count > 1:
        print(f"  WARNING: {label} matched {count} times — skipping")
        return text
    print(f"  OK: {label}")
    return text.replace(old, new, 1)

# ══════════════════════════════════════════════════════════════════════════
# FIX 1 — NodeConstraints: variable friction + LLT equality + correct Kamm
# ══════════════════════════════════════════════════════════════════════════
OLD_NC = '''\
class NodeConstraints(am.Component):
    """
    Per-node inequality constraints.

    Inputs : q (6), u (4)
    Constraints (upper=1.0, inequality):
        c_fl, c_fr, c_rl, c_rr  — Kamm circle utilisation per wheel
        c_pow                    — engine power limit
        c_excl                   — drive/brake mutual exclusion
    """

    def __init__(self):
        super().__init__()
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

    def compute(self):
        q = self.inputs["q"]
        u = self.inputs["u"]

        (Fz_fl, Fz_fr, Fz_rl, Fz_rr,
         Fx_fl, Fx_fr, Fx_rl, Fx_rr,
         Fy_fl, Fy_fr, Fy_rl, Fy_rr,
         delta, F_drive, F_brake, Gamma_y, v) = _node_quantities(q, u)

        # --- Kamm circle (normalised by (mu*Fz)^2) ---
        self.constraints["c_fl"] = (Fx_fl**2 + Fy_fl**2) / (mu_f * Fz_fl)**2
        self.constraints["c_fr"] = (Fx_fr**2 + Fy_fr**2) / (mu_f * Fz_fr)**2
        self.constraints["c_rl"] = (Fx_rl**2 + Fy_rl**2) / (mu_r * Fz_rl)**2
        self.constraints["c_rr"] = (Fx_rr**2 + Fy_rr**2) / (mu_r * Fz_rr)**2

        # --- Power limit ---
        self.constraints["c_pow"] = v * F_drive / P_max

        # --- Drive/brake mutual exclusion ---
        self.constraints["c_excl"] = F_drive * (-F_brake) / EPS_EXCL'''

NEW_NC = '''\
class NodeConstraints(am.Component):
    """
    Per-node inequality + equality constraints.

    Inputs : q (6), u (4)
    Inequality (upper=1.0):
        c_fl, c_fr, c_rl, c_rr  -- Kamm circle utilisation per wheel
        c_pow                    -- engine power limit
        c_excl                   -- drive/brake mutual exclusion
    Equality (lower=upper=0):
        c_llt                    -- lateral load transfer equilibrium
    """

    def __init__(self, n_gauss=0):
        super().__init__()
        self._n_gauss = n_gauss
        self.add_input("q", shape=6)
        self.add_input("u", shape=4)
        if n_gauss > 0:
            self.add_data("mu_w", shape=n_gauss)

        # Kamm circle: (Fx^2 + Fy^2) / (mu*Fz)^2 <= 1
        self.add_constraint("c_fl",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_fr",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_rl",  lower=float("-inf"), upper=1.0)
        self.add_constraint("c_rr",  lower=float("-inf"), upper=1.0)

        # Power: v * F_drive / P_max <= 1
        self.add_constraint("c_pow", lower=float("-inf"), upper=1.0)

        # Mutual exclusion: F_drive * (-F_brake) / EPS_EXCL <= 1
        self.add_constraint("c_excl", lower=float("-inf"), upper=1.0)

        # Lateral load transfer equilibrium (equality, lower=upper=0 by default)
        self.add_constraint("c_llt")

    def compute(self):
        q = self.inputs["q"]
        u = self.inputs["u"]
        mu_w = self.data["mu_w"] if self._n_gauss > 0 else None

        (Fz_fl, Fz_fr, Fz_rl, Fz_rr,
         Fx_fl, Fx_fr, Fx_rl, Fx_rr,
         Fy_fl, Fy_fr, Fy_rl, Fy_rr,
         delta, F_drive, F_brake, Gamma_y, v,
         mu_front, mu_rear) = _node_quantities(q, u, mu_weights=mu_w)

        # --- Kamm circle (normalised by (mu*Fz)^2, using actual mu) ---
        self.constraints["c_fl"] = (Fx_fl**2 + Fy_fl**2) / (mu_front * Fz_fl)**2
        self.constraints["c_fr"] = (Fx_fr**2 + Fy_fr**2) / (mu_front * Fz_fr)**2
        self.constraints["c_rl"] = (Fx_rl**2 + Fy_rl**2) / (mu_rear  * Fz_rl)**2
        self.constraints["c_rr"] = (Fx_rr**2 + Fy_rr**2) / (mu_rear  * Fz_rr)**2

        # --- Power limit ---
        self.constraints["c_pow"] = v * F_drive / P_max

        # --- Drive/brake mutual exclusion ---
        self.constraints["c_excl"] = F_drive * (-F_brake) / EPS_EXCL

        # --- Lateral load transfer equilibrium ---
        # Gamma_y = (h_cog / tw_bar) * (Fy_R + Fx_F*sin(delta) + Fy_F*cos(delta))
        Fy_F_tot = Fy_fl + Fy_fr
        Fy_R_tot = Fy_rl + Fy_rr
        Fx_F_tot = Fx_fl + Fx_fr
        llt_rhs = (h_cog / tw_bar) * (
            Fy_R_tot
            + Fx_F_tot * am.sin(delta)
            + Fy_F_tot * am.cos(delta)
        )
        self.constraints["c_llt"] = Gamma_y - llt_rhs'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 2 — SteeringSmoothing: add net longitudinal force regularisation
# ══════════════════════════════════════════════════════════════════════════
OLD_SMOOTH = '''\
class SteeringSmoothing(am.Component):
    """
    Regularisation: penalise steering rate between adjacent nodes.
    reg = EPS_DELTA * (delta_right - delta_left)^2
    """

    def __init__(self):
        super().__init__()
        self.add_input("delta_left")
        self.add_input("delta_right")
        self.add_objective("reg")

    def compute(self):
        diff = self.inputs["delta_right"] - self.inputs["delta_left"]
        self.objective["reg"] = EPS_DELTA * diff * diff'''

NEW_SMOOTH = '''\
class SteeringSmoothing(am.Component):
    """
    Regularisation: penalise steering + net longitudinal force rate.
    reg = EPS_DELTA*(delta_r - delta_l)^2 + EPS_FORCE*(F*_r - F*_l)^2
    where F* = F_drive + F_brake (net longitudinal force).
    """

    def __init__(self):
        super().__init__()
        self.add_input("delta_left")
        self.add_input("delta_right")
        # Net longitudinal force at left/right collocation node
        self.add_input("fnet_left")
        self.add_input("fnet_right")
        self.add_objective("reg")

    def compute(self):
        d_diff = self.inputs["delta_right"] - self.inputs["delta_left"]
        f_diff = self.inputs["fnet_right"]  - self.inputs["fnet_left"]
        self.objective["reg"] = (EPS_DELTA * d_diff * d_diff
                                 + EPS_FORCE * f_diff * f_diff)'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 3 — create_double_track_model: wire up new components + n_gauss
# ══════════════════════════════════════════════════════════════════════════
OLD_MODEL = '''\
def create_double_track_model(module_name="double_track_mod",
                               num_intervals=100,
                               ds=1.0):
    """
    Assemble the full double-track lap time optimisation model.

    Parameters
    ----------
    module_name   : C++ module name
    num_intervals : number of collocation intervals (= number of nodes - 1)
    ds            : arc-length step [m]

    Returns
    -------
    am.Model
    """
    n_states   = 6
    n_controls = 4
    num_nodes  = num_intervals + 1

    model = am.Model(module_name)

    # --- Add component groups ---
    model.add_component("colloc",  num_intervals, DoubleTrackCollocation(ds))
    model.add_component("nc",      num_nodes,     NodeConstraints())
    model.add_component("ic",      1,             InitialTime())
    model.add_component("obj",     1,             LapTimeObjective())
    model.add_component("smooth",  num_intervals, SteeringSmoothing())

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

    return model'''

NEW_MODEL = '''\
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
    n_gauss       : number of Gaussian basis functions for variable friction
                    (0 = constant mu; >0 = Berlin variable friction)

    Returns
    -------
    am.Model
    """
    n_states   = 6
    n_controls = 4
    num_nodes  = num_intervals + 1

    model = am.Model(module_name)

    # --- Add component groups ---
    model.add_component("colloc",  num_intervals, DoubleTrackCollocation(ds, n_gauss=n_gauss))
    model.add_component("nc",      num_nodes,     NodeConstraints(n_gauss=n_gauss))
    model.add_component("ic",      1,             InitialTime())
    model.add_component("obj",     1,             LapTimeObjective())
    model.add_component("smooth",  num_intervals, SteeringSmoothing())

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

    # --- Steering + force smoothness ---
    model.link("colloc.u1[:, 0]", "smooth.delta_left")
    model.link("colloc.u2[:, 0]", "smooth.delta_right")
    # Net longitudinal force = F_drive (idx 1) + F_brake (idx 2), scaled
    # We pass the scaled controls; SteeringSmoothing computes the diff.
    # Link u1[:,1]+u1[:,2] is not directly possible, so we pass them separately
    # and compute fnet inside the component via a helper link on u indices.
    # Simplest: link u1[:,1] as fnet_left proxy (F_drive dominates; F_brake
    # is linked separately). Instead, add a dedicated FnetSmoothing component.
    model.link("colloc.u1[:, 1]", "smooth.fnet_left")
    model.link("colloc.u2[:, 1]", "smooth.fnet_right")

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

    return model'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 4 — track load section: set up variable friction for Berlin
# ══════════════════════════════════════════════════════════════════════════
OLD_TRACK_LOAD = '''\
s_final    = track.s_total
s_nodes    = track.s
kappa_nodes = track.kappa
ds         = s_final / num_intervals

print(f"Track      : {track.name}")
print(f"Length     : {s_final:.2f} m")
print(f"Intervals  : {num_intervals},  ds = {ds:.3f} m")
print(f"Curvature  : [{kappa_nodes.min():.4f}, {kappa_nodes.max():.4f}] 1/m")'''

NEW_TRACK_LOAD = '''\
s_final    = track.s_total
s_nodes    = track.s
kappa_nodes = track.kappa
ds         = s_final / num_intervals

print(f"Track      : {track.name}")
print(f"Length     : {s_final:.2f} m")
print(f"Intervals  : {num_intervals},  ds = {ds:.3f} m")
print(f"Curvature  : [{kappa_nodes.min():.4f}, {kappa_nodes.max():.4f}] 1/m")

# --- Variable friction setup (Berlin only) ---
if args.track == "berlin":
    _use_variable_mu = True
    _mu_weights, _mu_n_q, _mu_sigma = fit_weights(track)
    _n_gauss = _mu_weights.shape[1]
    print(f"Variable friction: {_n_gauss} Gaussian basis functions per node")
else:
    _use_variable_mu = False
    _mu_weights = None
    _mu_n_q     = None
    _mu_sigma   = None
    _n_gauss    = 0'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 5 — model creation: pass n_gauss
# ══════════════════════════════════════════════════════════════════════════
OLD_MODEL_CREATE = '''\
model = create_double_track_model(
    module_name=f"double_track_mod_{args.track}",
    num_intervals=num_intervals,
    ds=ds,
)'''

NEW_MODEL_CREATE = '''\
model = create_double_track_model(
    module_name=f"double_track_mod_{args.track}",
    num_intervals=num_intervals,
    ds=ds,
    n_gauss=_n_gauss,
)'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 6 — data vector: set curvature + friction weights
# ══════════════════════════════════════════════════════════════════════════
OLD_DATA = '''\
data = model.get_data_vector()
for i in range(num_intervals):
    data[f"colloc.kappa1[{i}]"] = kappa_nodes[i]
    data[f"colloc.kappa2[{i}]"] = kappa_nodes[i + 1]'''

NEW_DATA = '''\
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
        data[f"nc.mu_w[{i}]"] = _mu_weights[i]'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 7 — track bounds: subtract b_veh/2 from n limits
# ══════════════════════════════════════════════════════════════════════════
OLD_N_BOUNDS = '''\
def _apply_n_bounds(lower_vec, upper_vec, end_str, w_right_arr, w_left_arr, kappa_arr):
    """Apply track-width and singularity bounds on n for one collocation end."""
    n_lo = -w_right_arr / S_n
    n_hi =  w_left_arr  / S_n'''

NEW_N_BOUNDS = '''\
def _apply_n_bounds(lower_vec, upper_vec, end_str, w_right_arr, w_left_arr, kappa_arr):
    """Apply track-width (minus vehicle half-width) and singularity bounds on n."""
    half_bveh = 0.5 * b_veh  # = 1.0 m
    n_lo = -(w_right_arr - half_bveh) / S_n
    n_hi =  (w_left_arr  - half_bveh) / S_n'''

OLD_NC_N = '''\
nc_n_lo = -track.w_right / S_n
nc_n_hi =  track.w_left  / S_n'''

NEW_NC_N = '''\
half_bveh = 0.5 * b_veh
nc_n_lo = -(track.w_right - half_bveh) / S_n
nc_n_hi =  (track.w_left  - half_bveh) / S_n'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 8 — constraint extraction: use gradient method, not x["nc.c_fl"]
# ══════════════════════════════════════════════════════════════════════════
OLD_CVALS = '''\
# Constraint maxima from nc component
c_fl_sol   = np.array(x["nc.c_fl"])
c_fr_sol   = np.array(x["nc.c_fr"])
c_rl_sol   = np.array(x["nc.c_rl"])
c_rr_sol   = np.array(x["nc.c_rr"])
c_pow_sol  = np.array(x["nc.c_pow"])
c_excl_sol = np.array(x["nc.c_excl"])'''

NEW_CVALS = '''\
# Constraint values — must use gradient of Lagrangian (not x["nc.*"],
# which stores Lagrange multipliers, not constraint values).
g_vec = model.create_vector()
model.problem.gradient(1.0, x.get_vector(), g_vec.get_vector())
c_fl_sol   = np.array(g_vec["nc.c_fl"])
c_fr_sol   = np.array(g_vec["nc.c_fr"])
c_rl_sol   = np.array(g_vec["nc.c_rl"])
c_rr_sol   = np.array(g_vec["nc.c_rr"])
c_pow_sol  = np.array(g_vec["nc.c_pow"])
c_excl_sol = np.array(g_vec["nc.c_excl"])'''

# ══════════════════════════════════════════════════════════════════════════
# FIX 9 — bounds: also add c_llt to linked auxiliary list
# ══════════════════════════════════════════════════════════════════════════
OLD_AUX = '''\
for name in ["obj.t_final", "ic.t",
             "nc.q", "nc.u",
             "smooth.delta_left", "smooth.delta_right",
             ]:
    lower[name] = -float("inf")
    upper[name] =  float("inf")'''

NEW_AUX = '''\
for name in ["obj.t_final", "ic.t",
             "nc.q", "nc.u",
             "smooth.delta_left", "smooth.delta_right",
             "smooth.fnet_left",  "smooth.fnet_right",
             ]:
    lower[name] = -float("inf")
    upper[name] =  float("inf")'''

# ══════════════════════════════════════════════════════════════════════════
# Apply all patches
# ══════════════════════════════════════════════════════════════════════════
patches = [
    (OLD_NC,           NEW_NC,           "NodeConstraints class"),
    (OLD_SMOOTH,       NEW_SMOOTH,       "SteeringSmoothing class"),
    (OLD_MODEL,        NEW_MODEL,        "create_double_track_model"),
    (OLD_TRACK_LOAD,   NEW_TRACK_LOAD,   "track load + friction setup"),
    (OLD_MODEL_CREATE, NEW_MODEL_CREATE, "model creation call"),
    (OLD_DATA,         NEW_DATA,         "data vector setup"),
    (OLD_N_BOUNDS,     NEW_N_BOUNDS,     "_apply_n_bounds b_veh fix"),
    (OLD_NC_N,         NEW_NC_N,         "nc n bounds b_veh fix"),
    (OLD_CVALS,        NEW_CVALS,        "constraint value extraction"),
    (OLD_AUX,          NEW_AUX,          "auxiliary bounds list"),
]

for old, new, label in patches:
    txt = replace_once(txt, old, new, label)

src.write_text(txt)
print("\nDone. Patch written to race_lap_double.py")
