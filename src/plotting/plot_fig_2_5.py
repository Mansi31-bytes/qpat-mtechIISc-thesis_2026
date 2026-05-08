# plot_fig_2_5.py
# Figure 2.5: Representative reconstructed PA images for phantom P05 (INC_3,
# full-depth centred inclusion) at 700 nm, 800 nm, and 880 nm.
#
# Loads from the existing dataset .npz files used for training.
#
# Run from project root:  python plot_fig_2_5.py
# Output: fig_2_5_reconstructions_p05.png

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
DATASET_DIR = ROOT / "dataset_zavg"   # change if your folder name differs
OUT_PATH = ROOT / "fig_2_5_reconstructions_p05.png"

# Three wavelengths to display
WAVELENGTHS = [700, 800, 880]
PHANTOM_ID = "P05"   # INC_3, full-depth centred

# --- Load samples ---
samples = []
for wl in WAVELENGTHS:
    fname = f"{PHANTOM_ID}_wl{wl}.npz"
    fpath = DATASET_DIR / fname
    if not fpath.exists():
        # Try alternative folder names
        alt_dirs = [ROOT / "dataset_v2", ROOT / "dataset", ROOT / "dataset_zaveraged_v2"]
        for alt in alt_dirs:
            cand = alt / fname
            if cand.exists():
                fpath = cand
                break
    if not fpath.exists():
        print(f"ERROR: {fname} not found in {DATASET_DIR} or alternatives")
        print("Edit DATASET_DIR at the top of this script to point to your z-averaged dataset folder")
        sys.exit(1)
    d = np.load(fpath, allow_pickle=True)
    samples.append({
        "wl": wl,
        "image": d["features_das"].astype(np.float32),
    })
    print(f"Loaded {fname}: image shape {d['features_das'].shape}")

# --- Determine common color scale ---
# Use 1st-99th percentile across all three images so the contrast is comparable
all_pixels = np.concatenate([s["image"].flatten() for s in samples])
vmin, vmax = np.percentile(all_pixels, [1, 99])
print(f"Display range: vmin={vmin:.2f}, vmax={vmax:.2f}")

# --- Plot ---
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
fig.suptitle(f"Phantom {PHANTOM_ID} (INC_3, full-depth centred): reconstructed PA images",
             fontsize=12, y=1.02)

for ax, s in zip(axes, samples):
    im = ax.imshow(s["image"], cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_title(f"{s['wl']} nm" + (" (ICG peak)" if s["wl"] == 800 else ""), fontsize=11)
    ax.axis("off")

# Single shared colorbar
cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.05, aspect=40)
cbar.set_label("PA signal (arbitrary units)", fontsize=10)

plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")