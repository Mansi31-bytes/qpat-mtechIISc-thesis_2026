# plot_fig_1_4_method_taxonomy.py
# Figure 1.4: Three classes of mu_a recovery methods in QPAT
# Tree diagram showing model-based, spectral, and data-driven categories
# with example references for each.
#
# Run from project root:  python plot_fig_1_4_method_taxonomy.py
# Output: fig_1_4_method_taxonomy.png

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_1_4_method_taxonomy.png"

fig, ax = plt.subplots(figsize=(13, 8))
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis("off")

# --- Root node ---
def add_box(x, y, w, h, text, facecolor, edgecolor, fontsize=10,
            fontweight="normal", textcolor="black"):
    box = FancyBboxPatch((x - w/2, y - h/2), w, h,
                          boxstyle="round,pad=0.05",
                          facecolor=facecolor, edgecolor=edgecolor,
                          linewidth=1.5, zorder=3)
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            color=textcolor, fontweight=fontweight, zorder=4)

# Root
ROOT_X, ROOT_Y = 7, 9
add_box(ROOT_X, ROOT_Y, 5.5, 0.9,
        "Recovering optical absorption coefficient $\\mu_a$ from PA images",
        facecolor="#34495e", edgecolor="black",
        fontsize=11.5, fontweight="bold", textcolor="white")

# Three category boxes
cat_y = 7
cat_w, cat_h = 3.6, 0.95
cat_data = [
    {
        "x": 2.5, "title": "1. Model-based\niterative methods",
        "color": "#aed6f1", "edge": "#1a5276",
        "examples": [
            "\u2022 Iterative inversion of forward models",
            "\u2022 Diffusion or radiative transfer + wave eq.",
            "\u2022 Cox et al. 2006 [10]",
        ],
        "limitation": "High computational cost\nSensitive to scattering distribution"
    },
    {
        "x": 7, "title": "2. Spectral\nunmixing methods",
        "color": "#abebc6", "edge": "#1e8449",
        "examples": [
            "\u2022 Linear and non-linear unmixing",
            "\u2022 Eigenspectra-based",
            "\u2022 Tzoumas et al. 2016 [11]",
            "\u2022 Cox et al. 2009 [12]",
        ],
        "limitation": "Sensitive to spectral colouring\nrequires multi-wavelength data"
    },
    {
        "x": 11.5, "title": "3. Data-driven\n(deep learning)",
        "color": "#f5cba7", "edge": "#a04000",
        "examples": [
            "\u2022 U-Net regression networks",
            "\u2022 Trained on simulated or real data",
            "\u2022 Gr\u00f6hl et al. 2024 [18] (this thesis)",
            "\u2022 Hauptmann et al. 2018 [31]",
        ],
        "limitation": "Requires training data\nGeneralisation challenges"
    },
]

for cd in cat_data:
    add_box(cd["x"], cat_y, cat_w, cat_h,
            cd["title"],
            facecolor=cd["color"], edgecolor=cd["edge"],
            fontsize=11, fontweight="bold")

    # Example bullet list
    bullets = "\n".join(cd["examples"])
    ax.text(cd["x"], 5.4, bullets, ha="center", va="center",
            fontsize=9, color="#1c2833",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor=cd["edge"], linewidth=1))

    # Limitation box
    ax.text(cd["x"], 3.0, "Limitation:\n" + cd["limitation"],
            ha="center", va="center", fontsize=8.5, color="#7b241c",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fadbd8",
                      edgecolor="#a93226", linewidth=1))

# Connecting arrows from root to each category
for cd in cat_data:
    arrow = FancyArrowPatch((ROOT_X, ROOT_Y - 0.5),
                            (cd["x"], cat_y + cat_h/2),
                            arrowstyle="-|>", mutation_scale=15,
                            color="#566573", lw=1.5, zorder=2)
    ax.add_patch(arrow)

# Highlight box for "this thesis"
highlight = FancyBboxPatch((9.7, 1.3), 3.6, 0.7,
                           boxstyle="round,pad=0.05",
                           facecolor="#fef9e7", edgecolor="#b7950b",
                           linewidth=2, zorder=3)
ax.add_patch(highlight)
ax.text(11.5, 1.65, "This thesis adapts the data-driven\napproach of Gr\u00f6hl et al. [18]",
        ha="center", va="center", fontsize=9.5, color="#7d6608",
        fontweight="bold", zorder=4)

# Title
ax.text(7, 0.4,
        "Methods are reviewed in Section 1.4. Each class trades off accuracy, "
        "computational cost, and data requirements differently.",
        ha="center", fontsize=9.5, style="italic", color="#555")

plt.suptitle("Three classes of $\\mu_a$ recovery methods in quantitative PAT",
             fontsize=14, fontweight="bold", y=0.98)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")