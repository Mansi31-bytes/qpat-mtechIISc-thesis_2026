# plot_fig_2_2.py
# Figure 2.2: DIS-measured mu_a and mu_s' spectra of background and all
# inclusion materials across 700-900 nm.
#
# Two-panel figure: left = mu_a, right = mu_s'.
# Background drawn as a bold black line; inclusions colored by ICG concentration.
#
# Run from project root:  python plot_fig_2_2.py
# Output: fig_2_2_dis_spectra.png

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.colors import Normalize

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
MATERIALS_CSV = ROOT / "materials.csv"
OUT_PATH = ROOT / "fig_2_2_dis_spectra.png"

# Load materials database
if not MATERIALS_CSV.exists():
    print(f"ERROR: {MATERIALS_CSV} not found.")
    sys.exit(1)

df = pd.read_csv(MATERIALS_CSV)
print(f"Loaded {len(df)} rows from materials.csv")
print(f"Columns: {list(df.columns)}")
print(f"Materials present: {sorted(df['material_id'].unique())}")

# ICG volumes (microliters of 1 mM stock) per material - used to color the lines
icg_volume = {
    "BG":     8,
    "INC_1":  15, "INC_2":  25, "INC_3":  30, "INC_4":  35, "INC_5":  40,
    "INC_6":  5,  "INC_7":  10, "INC_8":  20, "INC_9":  22, "INC_10": 28,
    "INC_11": 32, "INC_12": 50, "INC_13": 15, "INC_14": 35,
    # Test phantoms (only include if present in materials.csv)
    "INC_21": 30, "INC_22": 60, "INC_23": 30, "INC_24": 3,
}

# Limit to wavelengths 700 - 900 nm
df_plot = df[(df["wavelength_nm"] >= 700) & (df["wavelength_nm"] <= 900)].copy()

# Get unique materials in order
materials = [m for m in icg_volume.keys() if m in df_plot["material_id"].unique()]
print(f"Plotting {len(materials)} materials")

# Color map: by ICG volume
volumes = [icg_volume[m] for m in materials if m != "BG"]
norm = Normalize(vmin=min(volumes), vmax=max(volumes))
cmap = get_cmap("viridis")

# --- Plot ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for material in materials:
    sub = df_plot[df_plot["material_id"] == material].sort_values("wavelength_nm")
    if len(sub) == 0:
        continue
    wl = sub["wavelength_nm"].values
    mua = sub["mua_cm"].values
    musp = sub["mus_cm"].values

    if material == "BG":
        # Background drawn as bold solid black line
        axes[0].plot(wl, mua, color="black", linewidth=2.5, label="BG (background)", zorder=10)
        axes[1].plot(wl, musp, color="black", linewidth=2.5, label="BG (background)", zorder=10)
    else:
        # Inclusions colored by ICG volume
        color = cmap(norm(icg_volume[material]))
        # T1-T4 phantoms shown as dashed lines (test set)
        if material in ("INC_21", "INC_22", "INC_23", "INC_24"):
            linestyle, alpha, lw = "--", 0.9, 1.5
        else:
            linestyle, alpha, lw = "-", 0.85, 1.4
        axes[0].plot(wl, mua, color=color, linewidth=lw, linestyle=linestyle, alpha=alpha)
        axes[1].plot(wl, musp, color=color, linewidth=lw, linestyle=linestyle, alpha=alpha)

# Annotate the ICG peak
axes[0].axvline(800, color="grey", linestyle=":", linewidth=1, alpha=0.5)
axes[0].text(800, axes[0].get_ylim()[1] * 0.95, "ICG peak\n800 nm",
             ha="center", va="top", fontsize=9, color="grey",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="grey", alpha=0.85))

# Axis labels and titles
axes[0].set_xlabel("Wavelength (nm)", fontsize=11)
axes[0].set_ylabel("Absorption coefficient \u03BC$_a$ (cm$^{-1}$)", fontsize=11)
axes[0].set_title("(a) Optical absorption \u03BC$_a$", fontsize=12)
axes[0].grid(alpha=0.3)
axes[0].set_xlim(700, 900)

axes[1].set_xlabel("Wavelength (nm)", fontsize=11)
axes[1].set_ylabel("Reduced scattering coefficient \u03BC$_s$' (cm$^{-1}$)", fontsize=11)
axes[1].set_title("(b) Reduced scattering \u03BC$_s$'", fontsize=12)
axes[1].grid(alpha=0.3)
axes[1].set_xlim(700, 900)

# Color bar showing ICG volume mapping
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, orientation="vertical", pad=0.02, aspect=30, shrink=0.8)
cbar.set_label("ICG volume (\u03BCL of 1 mM stock)", fontsize=10)

# Legend on top-left of left axis (BG only - inclusions are colored by colorbar)
axes[0].legend(loc="upper left", fontsize=9, framealpha=0.95)

# Style
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("DIS-measured optical properties of phantom materials (700\u2013900 nm)",
             fontsize=13, y=1.02)

plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")