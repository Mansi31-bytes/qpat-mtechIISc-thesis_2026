# plot_fig_1_1_pa_effect.py
# Figure 1.1: The photoacoustic effect — three-stage schematic
# (a) Laser pulse illuminates tissue with absorbing chromophore
# (b) Chromophore absorbs light, heats, undergoes thermoelastic expansion
# (c) Acoustic wave propagates outward and is detected by ultrasound transducer
#
# Run from project root:  python plot_fig_1_1_pa_effect.py
# Output: fig_1_1_pa_effect.png

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from matplotlib.lines import Line2D
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_1_1_pa_effect.png"

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

panel_titles = [
    "(a) Optical absorption",
    "(b) Thermoelastic expansion",
    "(c) Acoustic detection"
]
panel_descriptions = [
    "Nanosecond laser pulse\nilluminates tissue.\nChromophore absorbs photons.",
    "Localised heating causes rapid\nthermoelastic expansion,\ngenerating a pressure rise.",
    "Pressure rise propagates as\nan ultrasound wave, detected\nby a transducer at the surface."
]

# Common settings
TISSUE_COLOR = "#fde7d4"   # tan / soft pink for tissue
ABSORBER_COLOR = "#c0392b" # dark red for chromophore (e.g., haemoglobin)
LASER_COLOR = "#2ecc71"    # green for laser pulse
WAVE_COLOR = "#3498db"     # blue for acoustic wave

for ax in axes:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.axis("off")
    # Tissue background
    tissue = plt.Rectangle((0.5, 0.5), 9, 6.5, facecolor=TISSUE_COLOR,
                            edgecolor="#a87651", linewidth=1.5, zorder=1)
    ax.add_patch(tissue)

# ---- Panel (a): Laser pulse + chromophore ----
ax = axes[0]
# Chromophore at depth
chromo_a = Circle((5.5, 3.5), 0.55, color=ABSORBER_COLOR, zorder=4,
                   ec="darkred", lw=1.5)
ax.add_patch(chromo_a)
ax.text(5.5, 2.5, "Absorber\n(e.g., Hb)", ha="center", va="top",
        fontsize=9, color=ABSORBER_COLOR, fontweight="bold")

# Laser pulse arrows from above
for x_offset in [-1.2, -0.4, 0.4, 1.2]:
    arrow = FancyArrowPatch((5.5 + x_offset, 7.3), (5.5 + x_offset * 0.5, 4.2),
                            arrowstyle="-|>", mutation_scale=14,
                            color=LASER_COLOR, lw=2, zorder=3)
    ax.add_patch(arrow)
ax.text(5.5, 7.6, "Laser pulse (ns, NIR)", ha="center", fontsize=10,
        color="#1e8449", fontweight="bold")

# Tissue label
ax.text(1.0, 6.6, "Tissue", fontsize=9, color="#7d4f1d", style="italic")

# ---- Panel (b): Thermoelastic expansion ----
ax = axes[1]
# Slightly larger / glowing chromophore (heated)
glow = Circle((5.5, 3.5), 1.0, facecolor="#f1948a", alpha=0.45, zorder=2)
ax.add_patch(glow)
chromo_b = Circle((5.5, 3.5), 0.65, color=ABSORBER_COLOR, zorder=4,
                   ec="darkred", lw=1.5)
ax.add_patch(chromo_b)

# Outward expansion arrows
for angle_deg in range(0, 360, 45):
    a = np.deg2rad(angle_deg)
    x_start = 5.5 + 0.7 * np.cos(a)
    y_start = 3.5 + 0.7 * np.sin(a)
    x_end = 5.5 + 1.5 * np.cos(a)
    y_end = 3.5 + 1.5 * np.sin(a)
    arrow = FancyArrowPatch((x_start, y_start), (x_end, y_end),
                            arrowstyle="-|>", mutation_scale=10,
                            color="#e67e22", lw=1.7, zorder=3)
    ax.add_patch(arrow)

ax.text(5.5, 5.4, "ΔT \u2192 thermoelastic\nexpansion", ha="center",
        fontsize=10, color="#d35400", fontweight="bold")
ax.text(5.5, 1.8, "Pressure rise p₀ ∝ µₐΦ",
        ha="center", fontsize=10, color="#7b241c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor="#7b241c"))

# ---- Panel (c): Acoustic wave + transducer ----
ax = axes[2]
# Chromophore (acoustic source)
chromo_c = Circle((5.5, 3.5), 0.5, color=ABSORBER_COLOR, zorder=4,
                   ec="darkred", lw=1.5)
ax.add_patch(chromo_c)

# Concentric acoustic wavefronts
for r in [1.2, 1.9, 2.6, 3.3]:
    wedge = Wedge((5.5, 3.5), r, 30, 150, width=0.08,
                  facecolor=WAVE_COLOR, edgecolor=WAVE_COLOR, alpha=0.6, zorder=2)
    ax.add_patch(wedge)

# Transducer at top
trans = plt.Rectangle((4.0, 7.0), 3.0, 0.4, facecolor="#34495e",
                       edgecolor="black", lw=1.2, zorder=5)
ax.add_patch(trans)
ax.text(5.5, 7.7, "Ultrasound transducer", ha="center", fontsize=9.5,
        color="#1c2833", fontweight="bold")

# Arrow from wavefront to transducer
arrow = FancyArrowPatch((5.5, 6.3), (5.5, 6.95),
                        arrowstyle="-|>", mutation_scale=14,
                        color=WAVE_COLOR, lw=2, zorder=3)
ax.add_patch(arrow)
ax.text(7.0, 5.5, "Acoustic\nwave", ha="left", fontsize=9.5,
        color="#1f618d", fontweight="bold")

# ---- Apply panel titles and descriptions ----
for i, (ax, title, desc) in enumerate(zip(axes, panel_titles, panel_descriptions)):
    ax.set_title(title, fontsize=12, pad=10, fontweight="bold")
    # Description below
    ax.text(5, -0.4, desc, ha="center", va="top", fontsize=9,
            transform=ax.transData, color="#333")

# Connecting arrows between panels
for ax_left, ax_right in zip(axes[:-1], axes[1:]):
    fig.canvas.draw()
    # Use figure coords
    bbox_left = ax_left.get_position()
    bbox_right = ax_right.get_position()
    arrow = FancyArrowPatch(
        (bbox_left.x1 + 0.005, (bbox_left.y0 + bbox_left.y1) / 2),
        (bbox_right.x0 - 0.005, (bbox_right.y0 + bbox_right.y1) / 2),
        arrowstyle="-|>", mutation_scale=18, color="#555", lw=1.8,
        transform=fig.transFigure, zorder=10
    )
    fig.patches.append(arrow)

plt.suptitle("The photoacoustic effect", fontsize=14, fontweight="bold", y=0.98)

plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")