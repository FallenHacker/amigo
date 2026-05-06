"""
Computation Time Comparison — Berlin 2018 vs Monza (Modena 2019)
=================================================================
Produces a 2-panel figure:
  Left:  KKT residual vs iteration (convergence history)
  Right: cumulative wall-clock time vs iteration

Run:
    python plot_computation_time.py
"""

import matplotlib
matplotlib.use("Agg")
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load_run(json_path):
    with open(json_path) as f:
        d = json.load(f)
    iters = d["iterations"]
    it_nums  = [it["iteration"] for it in iters]
    residual = [it["residual"]  for it in iters]
    times    = [it["time"]      for it in iters]
    return it_nums, residual, times, d["converged"]


berlin_its, berlin_res, berlin_t, berlin_ok = load_run(BASE / "racecar_opt_data_berlin.json")
monza_its,  monza_res,  monza_t,  monza_ok  = load_run(BASE / "racecar_opt_data_monza.json")

berlin_total = berlin_t[-1]
monza_total  = monza_t[-1]

print("=" * 50)
print(f"{'Track':<20} {'Iters':>6} {'Wall time (s)':>14} {'Converged':>10}")
print("-" * 50)
print(f"{'Berlin 2018':<20} {len(berlin_its):>6} {berlin_total:>14.2f} {str(berlin_ok):>10}")
print(f"{'Monza 2019':<20} {len(monza_its):>6} {monza_total:>14.2f} {str(monza_ok):>10}")
print("=" * 50)
print(f"Time per iteration — Berlin: {berlin_total/len(berlin_its):.3f} s  |  Monza: {monza_total/len(monza_its):.3f} s")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Solver Performance: Berlin 2018 vs Monza (Modena 2019)", fontsize=12, fontweight="bold")

# ── Left: KKT residual ───────────────────────────────────────────────────────
ax = axes[0]
ax.semilogy(berlin_its, berlin_res, "b-o", ms=4, lw=1.8,
            label=f"Berlin 2018  ({len(berlin_its)} iters, {berlin_total:.1f} s)")
ax.semilogy(monza_its,  monza_res,  "r-s", ms=4, lw=1.8,
            label=f"Monza 2019   ({len(monza_its)} iters, {monza_total:.1f} s)")
ax.axhline(1e-3, color="k", ls="--", lw=1.0, label="Tolerance 1e-3")
ax.set_xlabel("Iteration")
ax.set_ylabel("KKT residual norm")
ax.set_title("Convergence History")
ax.legend(fontsize=9)
ax.grid(True, which="both", alpha=0.3)

# ── Right: cumulative wall time ───────────────────────────────────────────────
ax = axes[1]
ax.plot(berlin_its, berlin_t, "b-o", ms=4, lw=1.8,
        label=f"Berlin 2018  ({berlin_total:.1f} s total)")
ax.plot(monza_its,  monza_t,  "r-s", ms=4, lw=1.8,
        label=f"Monza 2019   ({monza_total:.1f} s total)")
ax.set_xlabel("Iteration")
ax.set_ylabel("Cumulative wall-clock time (s)")
ax.set_title("Computation Time")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Annotate final times
ax.annotate(f"{berlin_total:.1f} s", xy=(berlin_its[-1], berlin_t[-1]),
            xytext=(-40, 8), textcoords="offset points",
            fontsize=9, color="blue",
            arrowprops=dict(arrowstyle="->", color="blue", lw=0.8))
ax.annotate(f"{monza_total:.1f} s", xy=(monza_its[-1], monza_t[-1]),
            xytext=(-40, -18), textcoords="offset points",
            fontsize=9, color="red",
            arrowprops=dict(arrowstyle="->", color="red", lw=0.8))

fig.tight_layout()
fig.savefig("computation_time_comparison.png", dpi=150)
print("Saved computation_time_comparison.png")
