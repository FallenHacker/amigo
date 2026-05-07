"""
Track layout plots showing centerline and boundaries for Berlin and Monza.
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '.')
from tracks import berlin_2018, monza

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

for ax, (name, track_fn, kwargs) in zip(axes, [
    ("Berlin 2018 Formula E", berlin_2018, {"num_nodes": 301, "s_smooth": 0.1}),
    ("Monza (Autodromo Nazionale)", monza,  {"num_nodes": 301, "s_smooth": 5.0, "half_width": 6.0}),
]):
    t = track_fn(**kwargs)

    # Compute track edges
    dx = np.gradient(t.raw_x, t.raw_s)
    dy = np.gradient(t.raw_y, t.raw_s)
    mag = np.sqrt(dx**2 + dy**2)
    mag = np.where(mag < 1e-12, 1e-12, mag)
    nx, ny = -dy / mag, dx / mag

    x_left  = t.raw_x + t.raw_w_left  * nx
    y_left  = t.raw_y + t.raw_w_left  * ny
    x_right = t.raw_x - t.raw_w_right * nx
    y_right = t.raw_y - t.raw_w_right * ny

    ax.fill(np.append(x_left, x_right[::-1]),
            np.append(y_left, y_right[::-1]),
            color="0.88", zorder=0, label="Track surface")
    ax.plot(x_left,  y_left,  "k-", lw=1.2, alpha=0.7)
    ax.plot(x_right, y_right, "k-", lw=1.2, alpha=0.7)
    ax.plot(t.raw_x, t.raw_y, "b--", lw=1.0, alpha=0.5, label="Centerline")
    ax.plot(t.raw_x[0], t.raw_y[0], "go", ms=8, label="Start/Finish")

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"{name}\nLength: {t.s_total:.0f} m", fontsize=11)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.2)

fig.suptitle("Track Layouts with Spline-Smoothed Centerline and Boundaries",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("track_layouts.png", dpi=150, bbox_inches="tight")
print("Saved track_layouts.png")
plt.show()
