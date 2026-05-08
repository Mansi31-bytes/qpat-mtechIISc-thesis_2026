# plot_fig_1_2_fluence_ambiguity.py
# Figure 1.2: Fluence-absorption ambiguity
# Two scenarios producing identical PA signals:
#   Scenario A: high fluence × low mu_a
#   Scenario B: low fluence × high mu_a
#
# Run from project root:  python plot_fig_1_2_fluence_ambiguity.py
# Output: fig_1_2_fluence_ambiguity.png

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_1_2_fluence_ambiguity.png"

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

# Common settings
TISSUE_COLOR = "#fde7d4"
TISSUE_EDGE = "#a87651"

scenarios = [
    {
        "title": "Scenario A: high fluence × low \u03BC$_a$",
        "fluence_label": "High fluence",
        "fluence_n_arrows": 8,
        "fluence_color": "#27ae60",   # bright green = lots of light
        "mua_label": "Low \u03BC$_a$",
        "mua_color": "#f5b7b1",        # pale red = low absorption
        "mua_value": "\u03BC$_a$ = 0.5 cm$^{-1}$",
        "fluence_value": "\u03A6 = 4.0 a.u.",
    },
    {
        "title": "Scenario B: low fluence × high \u03BC$_a$",
        "fluence_label": "Low fluence",
        "fluence_n_arrows": 3,
        "fluence_color": "#82e0aa",   # pale green = less light
        "mua_label": "High \u03BC$_a$",
        "mua_color": "#922b21",        # dark red = high absorption
        "mua_value": "\u03BC$_a$ = 2.0 cm$^{-1}$",
        "fluence_value": "\u03A6 = 1.0 a.u.",
    },
]

for ax, sc in zip(axes, scenarios):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 9)
    ax.set_aspect("equal")
    ax.axis("off")

    # Tissue rectangle
    tissue = Rectangle((0.5, 0.5), 9, 7.5, facecolor=TISSUE_COLOR,
                       edgecolor=TISSUE_EDGE, linewidth=1.5, zorder=1)
    ax.add_patch(tissue)
    ax.text(1.0, 7.5, "Tissue", fontsize=9, color="#7d4f1d", style="italic")

    # Chromophore in centre with appropriate shade
    chromo = Circle((5.0, 3.5), 0.7, facecolor=sc["mua_color"],
                    edgecolor="#7b241c", linewidth=1.5, zorder=4)
    ax.add_patch(chromo)
    ax.text(5.0, 2.4, sc["mua_label"], ha="center", va="top",
            fontsize=11, color="#7b241c", fontweight="bold")
    ax.text(5.0, 1.9, sc["mua_value"], ha="center", va="top",
            fontsize=9.5, color="#7b241c", style="italic")

    # Light arrows from above
    n_arrows = sc["fluence_n_arrows"]
    arrow_x_positions = np.linspace(2.5, 7.5, n_arrows)
    for x in arrow_x_positions:
        # Arrows stop at the chromophore boundary (offset)
        x_chromo = 5.0 + (x - 5.0) * 0.18
        y_chromo = 3.5 + 0.8
        arrow = FancyArrowPatch((x, 8.2), (x_chromo, y_chromo),
                                arrowstyle="-|>", mutation_scale=12,
                                color=sc["fluence_color"], lw=2, zorder=3)
        ax.add_patch(arrow)

    # Fluence label above
    ax.text(5.0, 8.6, sc["fluence_label"], ha="center", fontsize=11,
            color=sc["fluence_color"], fontweight="bold")
    ax.text(5.0, 8.2, sc["fluence_value"], ha="center", fontsize=9.5,
            color=sc["fluence_color"], style="italic")

    ax.set_title(sc["title"], fontsize=12, fontweight="bold", pad=10)

# Add the "= same signal" arrow between the two panels
fig.canvas.draw()
bbox_left = axes[0].get_position()
bbox_right = axes[1].get_position()

# Equation showing PA signal computation: p_0 = mu_a * Phi
# For A: 0.5 * 4.0 = 2.0
# For B: 2.0 * 1.0 = 2.0
# => Same recorded PA signal!
fig.text((bbox_left.x1 + bbox_right.x0) / 2, 0.55,
         "=", fontsize=42, ha="center", va="center",
         color="#2c3e50", fontweight="bold")
fig.text((bbox_left.x1 + bbox_right.x0) / 2, 0.42,
         "Same PA signal", fontsize=11, ha="center", va="center",
         color="#2c3e50", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#fcf3cf",
                   edgecolor="#b7950b", linewidth=1.3))

# Bottom annotation: the PA signal equation
fig.text(0.5, 0.02,
         "PA signal $p_0 = \\mu_a \\cdot \\Phi$. Both scenarios yield $p_0 = 2.0$ a.u. — "
         "from the recorded image alone, $\\mu_a$ and $\\Phi$ cannot be separated.",
         ha="center", fontsize=10.5, style="italic", color="#555")

plt.suptitle("The fluence–absorption ambiguity in photoacoustic imaging",
             fontsize=14, fontweight="bold", y=0.98)

plt.subplots_adjust(top=0.88, bottom=0.12)
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")