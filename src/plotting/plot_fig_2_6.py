# plot_fig_2_6.py
# Figure 2.6: Dataset construction pipeline schematic, generated from real P05 data
# at 800 nm. Four panels:
#   (a) Reconstructed PA image (input)
#   (b) Same image with single click marker overlaid at the inclusion centre
#   (c) Generated three-region segmentation mask (water / background / inclusion)
#   (d) Ground-truth mu_a map in cm-1
#
# Run from project root:  python plot_fig_2_6.py
# Output: fig_2_6_dataset_pipeline.png

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import ListedColormap, BoundaryNorm

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
DATASET_DIR = ROOT / "dataset_zavg"   # change if your folder name differs
OUT_PATH = ROOT / "fig_2_6_dataset_pipeline.png"

PHANTOM_ID = "P05"
WAVELENGTH = 800
FNAME = f"{PHANTOM_ID}_wl{WAVELENGTH}.npz"

# --- Locate the data file ---
fpath = DATASET_DIR / FNAME
if not fpath.exists():
    alt_dirs = [ROOT / "dataset_v2", ROOT / "dataset",
                ROOT / "dataset_zaveraged_v2", ROOT / "zaveraged_dataset"]
    for alt in alt_dirs:
        cand = alt / FNAME
        if cand.exists():
            fpath = cand
            break

if not fpath.exists():
    print(f"ERROR: {FNAME} not found in {DATASET_DIR} or alternatives.")
    print("Edit DATASET_DIR at the top of this script to point to your z-averaged dataset folder.")
    sys.exit(1)

print(f"Loading {fpath}")
d = np.load(fpath, allow_pickle=True)
print(f"Available keys: {list(d.keys())}")

# Extract data
pa_image = d["features_das"].astype(np.float32)
mua_map  = d["mua"].astype(np.float32)
seg_map  = d["segmentation"].astype(np.int32)
print(f"PA image shape: {pa_image.shape}, mua shape: {mua_map.shape}, seg shape: {seg_map.shape}")

# --- Recover inclusion centre from segmentation mask ---
# Pixels where seg == 2 are the inclusion; centre is their centroid.
inc_pixels = np.argwhere(seg_map == 2)
if len(inc_pixels) == 0:
    print("ERROR: No inclusion pixels (seg==2) found in segmentation mask.")
    sys.exit(1)
inc_cy, inc_cx = inc_pixels.mean(axis=0)
print(f"Inclusion centre (recovered from segmentation): ({inc_cx:.1f}, {inc_cy:.1f}) px")

# --- Display range for the PA image ---
vmin_pa, vmax_pa = np.percentile(pa_image, [1, 99])

# --- Build the 4-panel figure ---
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
fig.suptitle(f"Dataset construction pipeline (illustrated using P05 at 800 nm)",
             fontsize=13, y=1.02)

# Panel headers (numbered, coloured)
panel_styles = [
    {"num": "1", "title": "PA image", "color": "#1f77b4"},          # blue
    {"num": "2", "title": "Click", "color": "#2ca02c"},              # green
    {"num": "3", "title": "Segmentation", "color": "#9467bd"},       # purple
    {"num": "4", "title": "\u03BC$_a$ map", "color": "#ff7f0e"},     # orange
]

# ---- Panel 1: Raw PA reconstruction ----
ax = axes[0]
im0 = ax.imshow(pa_image, cmap="gray", vmin=vmin_pa, vmax=vmax_pa)
ax.set_title("Reconstructed PA image\n(input to dataset)", fontsize=10, pad=8)
ax.axis("off")
# Add panel number badge
ax.text(0.02, 0.98, panel_styles[0]["num"], transform=ax.transAxes, fontsize=14,
        fontweight="bold", color="white", ha="left", va="top",
        bbox=dict(boxstyle="circle,pad=0.4", facecolor=panel_styles[0]["color"],
                  edgecolor="none"))

# Colorbar below panel 1
cbar1 = fig.colorbar(im0, ax=ax, orientation="horizontal", fraction=0.045, pad=0.06, aspect=30)
cbar1.set_label("PA signal (arb. units)", fontsize=9)
cbar1.ax.tick_params(labelsize=8)

# ---- Panel 2: Same image with single click marker at inclusion centre ----
ax = axes[1]
ax.imshow(pa_image, cmap="gray", vmin=vmin_pa, vmax=vmax_pa)
# Single red click marker at recovered inclusion centre
ax.plot(inc_cx, inc_cy, marker="x", color="red", markersize=18, markeredgewidth=3,
        zorder=5)
# Annotate
ax.annotate("Single user click\nat inclusion centre",
            xy=(inc_cx, inc_cy), xytext=(inc_cx + 50, inc_cy - 60),
            fontsize=9, color="red",
            arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="red", alpha=0.95))
ax.set_title("Manual inclusion-centre identification\n(one click per phantom)",
             fontsize=10, pad=8)
ax.axis("off")
ax.text(0.02, 0.98, panel_styles[1]["num"], transform=ax.transAxes, fontsize=14,
        fontweight="bold", color="white", ha="left", va="top",
        bbox=dict(boxstyle="circle,pad=0.4", facecolor=panel_styles[1]["color"],
                  edgecolor="none"))

# ---- Panel 3: Three-region segmentation mask ----
ax = axes[2]
# Custom colormap: 0 = water (dark), 1 = background (mid), 2 = inclusion (bright)
seg_cmap = ListedColormap(["#1a1a1a", "#888888", "#f0f0f0"])
seg_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], seg_cmap.N)
im2 = ax.imshow(seg_map, cmap=seg_cmap, norm=seg_norm)
ax.set_title("Geometric segmentation mask\n(2 cm outer, 0.5 cm inner)",
             fontsize=10, pad=8)
ax.axis("off")
ax.text(0.02, 0.98, panel_styles[2]["num"], transform=ax.transAxes, fontsize=14,
        fontweight="bold", color="white", ha="left", va="top",
        bbox=dict(boxstyle="circle,pad=0.4", facecolor=panel_styles[2]["color"],
                  edgecolor="none"))
# Region legend
legend_x, legend_y = 8, 280
ax.text(legend_x, legend_y - 20, "Region labels:", fontsize=9, color="white",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7))
for i, (label, color) in enumerate([("0 = water", "#1a1a1a"),
                                     ("1 = background", "#888888"),
                                     ("2 = inclusion", "#f0f0f0")]):
    ax.add_patch(plt.Rectangle((legend_x, legend_y + 8 + i*14), 12, 10,
                                color=color, ec="white", lw=0.5))
    ax.text(legend_x + 18, legend_y + 16 + i*14, label,
            fontsize=8, color="white",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.6))

# ---- Panel 4: Ground-truth mu_a map ----
ax = axes[3]
# Determine sensible vmax
vmax_mua = max(np.percentile(mua_map[mua_map > 0], 99), 1.5)
im3 = ax.imshow(mua_map, cmap="hot", vmin=0, vmax=vmax_mua)
ax.set_title("Ground-truth \u03BC$_a$ map\n(DIS-derived, in cm$^{-1}$)",
             fontsize=10, pad=8)
ax.axis("off")
ax.text(0.02, 0.98, panel_styles[3]["num"], transform=ax.transAxes, fontsize=14,
        fontweight="bold", color="white", ha="left", va="top",
        bbox=dict(boxstyle="circle,pad=0.4", facecolor=panel_styles[3]["color"],
                  edgecolor="none"))

# Colorbar for mu_a map
cbar3 = fig.colorbar(im3, ax=ax, orientation="horizontal", fraction=0.045, pad=0.06, aspect=30)
cbar3.set_label("\u03BC$_a$ (cm$^{-1}$)", fontsize=9)
cbar3.ax.tick_params(labelsize=8)

# Bottom caption
fig.text(0.5, -0.02,
         "Pipeline: a single click on the inclusion centre is used to generate a "
         "three-region geometric mask, which is then populated with DIS-derived \u03BC$_a$ "
         "values per material to produce the training label.",
         ha="center", fontsize=9, style="italic", color="#444")

plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")
