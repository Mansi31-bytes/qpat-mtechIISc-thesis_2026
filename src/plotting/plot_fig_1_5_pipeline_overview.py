# plot_fig_1_5_pipeline_overview.py
# Figure 1.5: Overall pipeline of the data-driven QPAT approach used in this thesis.
# Block diagram showing flow: Phantom fabrication -> DIS characterisation
# -> MSOT acquisition -> Reconstruction -> Network training -> mu_a prediction.
#
# Run from project root:  python plot_fig_1_5_pipeline_overview.py
# Output: fig_1_5_pipeline_overview.png

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_1_5_pipeline_overview.png"

fig, ax = plt.subplots(figsize=(15, 7))
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

# --- Helper to draw a stage box ---
def add_stage(x, y, w, h, title, subtitle, color_face, color_edge):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.1",
                          facecolor=color_face, edgecolor=color_edge,
                          linewidth=1.8, zorder=3)
    ax.add_patch(box)
    ax.text(x, y + 0.25, title, ha="center", va="center",
            fontsize=11, color=color_edge, fontweight="bold", zorder=4)
    ax.text(x, y - 0.35, subtitle, ha="center", va="center",
            fontsize=9, color="#1c2833", zorder=4)

# Stages along the top row (input → output)
stage_y = 7.0
stage_w, stage_h = 2.5, 1.6
stage_x_positions = [1.7, 4.7, 7.7, 10.7, 13.7]

stages = [
    {
        "title": "1. Phantom\nfabrication",
        "subtitle": "Agar + Intralipid + ICG\n(Section 2.2)",
        "color_face": "#fcf3cf", "color_edge": "#b7950b",
    },
    {
        "title": "2. DIS optical\ncharacterisation",
        "subtitle": "PerkinElmer Lambda 1050+\n+ IAD analysis (Section 2.3)",
        "color_face": "#d4efdf", "color_edge": "#1e8449",
    },
    {
        "title": "3. MSOT image\nacquisition",
        "subtitle": "iThera inVision 256-TF\n21 wavelengths (Section 2.4)",
        "color_face": "#aed6f1", "color_edge": "#1a5276",
    },
    {
        "title": "4. Image\nreconstruction",
        "subtitle": "patato 0.6.1, DAS\n(Section 2.5)",
        "color_face": "#d2b4de", "color_edge": "#6c3483",
    },
    {
        "title": "5. Network\ntraining",
        "subtitle": "U-Net regression\n5-fold CV (Section 2.8)",
        "color_face": "#f5cba7", "color_edge": "#a04000",
    },
]

for x, s in zip(stage_x_positions, stages):
    add_stage(x, stage_y, stage_w, stage_h,
              s["title"], s["subtitle"],
              s["color_face"], s["color_edge"])

# Arrows between stages
for x_left, x_right in zip(stage_x_positions[:-1], stage_x_positions[1:]):
    arrow = FancyArrowPatch((x_left + stage_w/2, stage_y),
                            (x_right - stage_w/2, stage_y),
                            arrowstyle="-|>", mutation_scale=18,
                            color="#566573", lw=2, zorder=2)
    ax.add_patch(arrow)

# Output box (separated, below)
output_x, output_y = 13.7, 4.0
output_w, output_h = 3.0, 1.6
add_stage(output_x, output_y, output_w, output_h,
          "Predicted \u03BC$_a$ map",
          "Quantitative recovery\n(Chapter 3 results)",
          "#f4d03f", "#9a7d0a")

# Vertical arrow from network training down to output
arrow = FancyArrowPatch((stage_x_positions[4], stage_y - stage_h/2),
                        (output_x, output_y + output_h/2),
                        arrowstyle="-|>", mutation_scale=18,
                        color="#566573", lw=2, zorder=2)
ax.add_patch(arrow)

# Branch labels showing the data flow
ax.text(2.0, 5.8, "Phantoms\nfabricated", fontsize=8.5, color="#7d6608",
        ha="center", style="italic")
ax.text(4.7, 5.8, "Ground-truth\n\u03BC$_a$ database", fontsize=8.5, color="#1e8449",
        ha="center", style="italic")
ax.text(7.7, 5.8, "Raw PA data\n(.bin files)", fontsize=8.5, color="#1a5276",
        ha="center", style="italic")
ax.text(10.7, 5.8, "Reconstructed\nimages (288×288)", fontsize=8.5, color="#6c3483",
        ha="center", style="italic")

# Three deployment configurations as a side-note
config_y = 1.5
config_box = FancyBboxPatch((0.5, config_y - 0.6), 9, 1.4,
                             boxstyle="round,pad=0.1",
                             facecolor="#f8f9f9", edgecolor="#666",
                             linewidth=1.3, linestyle="--", zorder=3)
ax.add_patch(config_box)
ax.text(5.0, config_y + 0.4, "Three deployment configurations evaluated:",
        ha="center", fontsize=10, fontweight="bold", color="#333")
ax.text(5.0, config_y - 0.1,
        "Configuration A: zero-shot inference  |  "
        "Configuration B: rescaled inputs  |  "
        "Configuration C: locally trained network",
        ha="center", fontsize=9, color="#444")
ax.text(5.0, config_y - 0.5,
        "(Sections 2.8 and 3.3 - 3.7)",
        ha="center", fontsize=8.5, color="#666", style="italic")

# Title
plt.suptitle("Pipeline overview: data-driven QPAT for tissue-mimicking phantoms",
             fontsize=14, fontweight="bold", y=0.96)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")