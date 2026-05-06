"""
Pacejka tire model verification plots.
Shows Fy vs slip angle for front and rear tires at multiple normal loads.
"""

import numpy as np
import matplotlib.pyplot as plt

# Pacejka parameters (from Christ et al. 2021, Table A2)
params = {
    "front": {"B": 9.62, "C": 2.59, "E": 1.0, "Fz0": 3000.0, "eps": -0.0813, "mu": 1.0},
    "rear":  {"B": 8.62, "C": 2.65, "E": 1.0, "Fz0": 3000.0, "eps": -0.1263, "mu": 1.0},
}

def pacejka(alpha, mu, B, C, E, Fz, Fz0, eps):
    """Extended Pacejka Magic Formula lateral force."""
    Ba = B * alpha
    return mu * Fz * (1.0 + eps * Fz / Fz0) * np.sin(
        C * np.arctan(Ba - E * (Ba - np.arctan(Ba)))
    )

# Slip angle range
alpha = np.linspace(-0.3, 0.3, 500)  # radians (~17 deg)
alpha_deg = np.degrees(alpha)

# Normal loads to plot
Fz_values = [2000, 3000, 4000, 6000, 8000]  # N
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, axle in zip(axes, ["front", "rear"]):
    p = params[axle]
    for Fz, color in zip(Fz_values, colors):
        Fy = pacejka(alpha, p["mu"], p["B"], p["C"], p["E"], Fz, p["Fz0"], p["eps"])
        ax.plot(alpha_deg, Fy / 1000, color=color, lw=2,
                label=f"Fz = {Fz/1000:.0f} kN")

    ax.axhline(0, color="k", lw=0.5, alpha=0.5)
    ax.axvline(0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlabel("Slip angle α (deg)", fontsize=12)
    ax.set_ylabel("Lateral force Fy (kN)", fontsize=12)
    ax.set_title(f"{axle.capitalize()} tire — Extended Pacejka\n"
                 f"B={p['B']}, C={p['C']}, E={p['E']}, ε={p['eps']}", fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-18, 18)

fig.suptitle("Pacejka Tire Force Characteristics — Formula E (Christ et al. 2021)",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("pacejka_curves.png", dpi=150, bbox_inches="tight")
print("Saved pacejka_curves.png")

# --- Second plot: load degression effect ---
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

for ax, axle in zip(axes2, ["front", "rear"]):
    p = params[axle]
    Fz_range = np.linspace(500, 10000, 200)
    # Peak lateral force at optimal slip angle (~0.1 rad)
    alpha_peak = 0.1
    Fy_peak = [pacejka(alpha_peak, p["mu"], p["B"], p["C"], p["E"], Fz, p["Fz0"], p["eps"])
               for Fz in Fz_range]
    # Linear reference (no degression)
    Fy_linear = [p["mu"] * Fz * np.sin(p["C"] * np.arctan(p["B"] * alpha_peak))
                 for Fz in Fz_range]

    ax.plot(Fz_range / 1000, np.array(Fy_peak) / 1000, "b-", lw=2, label="With degression (ε<0)")
    ax.plot(Fz_range / 1000, np.array(Fy_linear) / 1000, "r--", lw=2, label="Without degression")
    ax.set_xlabel("Normal load Fz (kN)", fontsize=12)
    ax.set_ylabel("Peak lateral force Fy (kN)", fontsize=12)
    ax.set_title(f"{axle.capitalize()} tire — Load degression effect\nε = {p['eps']}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

fig2.suptitle("Load-Dependent Friction Degression (ε < 0 reduces grip at high loads)",
              fontsize=12, fontweight="bold")
fig2.tight_layout()
fig2.savefig("pacejka_degression.png", dpi=150, bbox_inches="tight")
print("Saved pacejka_degression.png")

plt.show()
