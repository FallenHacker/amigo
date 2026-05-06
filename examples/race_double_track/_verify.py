import pathlib
p = pathlib.Path(__file__).parent / "race_lap_double.py"
txt = p.read_text()

checks = [
    ("friction import",             "from friction_map import"),
    ("EPS_FORCE",                   "EPS_FORCE"),
    ("NodeConstraints n_gauss",     "def __init__(self, n_gauss=0)"),
    ("LLT equality constraint",     "c_gamma"),
    ("LLT rhs computation",         "Gamma_y_eq"),
    ("SteeringSmoothing fnet",      "fnet_left"),
    ("create_model n_gauss param",  "n_gauss=0"),
    ("b_veh in n_bounds",           "half_bveh"),
    ("variable friction setup",     "_use_variable_mu"),
    ("gradient constraint extract", "model.problem.gradient"),
    ("mu_weights in data vector",   "colloc.mu_w1"),
    ("nc mu_w data",                "nc.mu_w"),
]

all_ok = True
for label, pattern in checks:
    found = pattern in txt
    status = "OK" if found else "MISSING"
    if not found:
        all_ok = False
    print(f"  [{status}] {label}")

print()
if all_ok:
    print("All checks passed!")
else:
    print("Some items still missing.")
