# plot_fig_2_1.py
# Figure 2.1: Matrix material screening bar chart
# Compares mu_s' at 800 nm for agar, PVA-5%, PVA-10%, gelatin
# against the target soft-tissue range (5-15 cm-1)
#
# Run from project root:  python plot_fig_2_1.py
# Output: fig_2_1_matrix_screening.png

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_2_1_matrix_screening.png"

# Data from Table 2.1
materials = ["Agar\n(clear gel)", "PVA\n5% w/v", "PVA\n10% w/v", "Gelatin\n+ Intralipid"]
musp_values = [0.000, 254.17, 102.18, 0.0]   # cm-1; gelatin n/a, set to 0 for plotting
gelatin_na = True   # Mark gelatin as "no measurement"

# Target soft-tissue range at 800 nm
TARGET_LOW = 5.0
TARGET_HIGH = 15.0

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 5.5))

x_positions = np.arange(len(materials))
bar_colors = ["#2ca02c", "#d62728", "#d62728", "#7f7f7f"]   # agar=green, PVA=red, gelatin=grey

# Plot bars (use log scale to see the spread)
bars = ax.bar(x_positions, musp_values, color=bar_colors, edgecolor="black", linewidth=1.2, zorder=3)

# Shade the target physiological range
ax.axhspan(TARGET_LOW, TARGET_HIGH, color="#1f77b4", alpha=0.18, zorder=1,
           label=f"Soft-tissue target range\n(approx. {TARGET_LOW:.0f}\u201315 cm$^{{-1}}$)")

# Add value labels on top of each bar
for i, (bar, val) in enumerate(zip(bars, musp_values)):
    if i == 3 and gelatin_na:
        ax.text(bar.get_x() + bar.get_width()/2, 0.5,
                "n/a\n(rejected:\nmechanical)",
                ha="center", va="bottom", fontsize=9, color="#555")
    else:
        ax.text(bar.get_x() + bar.get_width()/2, val + (val * 0.06 if val > 1 else 0.5),
                f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

# Use log scale to show the order-of-magnitude spread
ax.set_yscale("symlog", linthresh=1)
ax.set_ylim(0, 500)

ax.set_xticks(x_positions)
ax.set_xticklabels(materials, fontsize=10)
ax.set_ylabel("Reduced scattering coefficient \u03BC$_s$' at 800 nm (cm$^{-1}$)", fontsize=11)
ax.set_title("Matrix material screening at 800 nm", fontsize=12, pad=12)

# Annotation explaining log scale
ax.text(0.98, 0.97,
        "Note: log scale.\nPVA values are\norder-of-magnitude\nabove tissue range.",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", edgecolor="grey"))

ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")