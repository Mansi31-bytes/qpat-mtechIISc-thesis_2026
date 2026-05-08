# analyze_cnr.py
# Compare CNR between patato (DAS) and ViewMSOT (vendor BP) reconstructions
# for the 10 train phantoms.

import re
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
PATATO_DIR  = ROOT / "dataset_zavg"
VIEWMSOT_DIR = ROOT / "MSOT recons"

# -------- Geometry knobs --------
# ViewMSOT TIFFs are 300x300 covering ~25mm FOV (same as patato)
# We resize to 288x288 to match patato's native size
TARGET_SIZE = 288
# ViewMSOT has opposite y-axis convention from patato — flip vertically
FLIP_VIEWMSOT_Y = True
# --------------------------------

WAVELENGTHS = list(range(700, 901, 10))   # 700, 710, ..., 900

def load_viewmsot(scan_id, wl):
    """Load and align one ViewMSOT TIFF to patato's coordinate system."""
    folder = VIEWMSOT_DIR / f"Scan_{scan_id}_reconBP"
    if not folder.exists():
        # Try capital R variant
        folder = VIEWMSOT_DIR / f"Scan_{scan_id}_ReconBP"
    matches = list(folder.glob(f"*{wl}nm*.tiff"))
    if not matches:
        return None
    img = tifffile.imread(matches[0])
    if img.ndim == 3:                                       # RGBA -> grayscale
        img = img[..., :3].mean(axis=2).astype(np.float32)
    img = img.astype(np.float32)
    # Resize 300x300 -> 288x288
    factor = TARGET_SIZE / img.shape[0]
    img = zoom(img, factor, order=1)
    # Crop or pad if rounding misaligned
    if img.shape != (TARGET_SIZE, TARGET_SIZE):
        img = img[:TARGET_SIZE, :TARGET_SIZE]
    if FLIP_VIEWMSOT_Y:
        img = np.flipud(img)
    return img

def cnr(image, seg):
    """Contrast-to-Noise Ratio: |mean(inc) - mean(bg)| / std(bg)"""
    inc = (seg == 2)
    bg  = (seg == 1)
    if not inc.any() or not bg.any():
        return np.nan
    return abs(image[inc].mean() - image[bg].mean()) / (image[bg].std() + 1e-12)

# -------- Main loop --------
rows = []
for pid in range(1, 11):
    for wl in WAVELENGTHS:
        # Load patato
        patato_path = PATATO_DIR / f"P{pid:02d}_wl{wl}.npz"
        if not patato_path.exists():
            print(f"missing patato: P{pid:02d} wl{wl}")
            continue
        d = np.load(patato_path, allow_pickle=True)
        patato_img = d["features_das"]
        seg = d["segmentation"]
        gt_inc_mua = float(d["mua"][seg == 2].mean()) if (seg == 2).any() else np.nan
        gt_bg_mua  = float(d["mua"][seg == 1].mean()) if (seg == 1).any() else np.nan

        # Load ViewMSOT
        vm_img = load_viewmsot(pid, wl)
        if vm_img is None:
            print(f"missing ViewMSOT: P{pid:02d} wl{wl}")
            continue

        cnr_patato = cnr(patato_img, seg)
        cnr_vm     = cnr(vm_img, seg)

        rows.append({
            "phantom_id": pid,
            "wavelength": wl,
            "inc_material": str(d["inc_material"]),
            "gt_mua_inc": gt_inc_mua,
            "gt_mua_bg":  gt_bg_mua,
            "cnr_patato": cnr_patato,
            "cnr_viewmsot": cnr_vm,
        })

df = pd.DataFrame(rows)
print(f"\nLoaded {len(df)} (phantom × wavelength) pairs")
df.to_csv(ROOT / "cnr_comparison.csv", index=False)
print(f"Saved cnr_comparison.csv")

# -------- Aggregate stats --------
print("\n=== Aggregate CNR statistics ===")
print(f"Patato   CNR:   mean={df['cnr_patato'].mean():.3f}  median={df['cnr_patato'].median():.3f}")
print(f"ViewMSOT CNR:   mean={df['cnr_viewmsot'].mean():.3f}  median={df['cnr_viewmsot'].median():.3f}")
print(f"Patato wins on: {(df['cnr_patato'] > df['cnr_viewmsot']).sum()}/{len(df)} samples")

# Correlation with ground-truth contrast (delta mua)
df["gt_delta_mua"] = df["gt_mua_inc"] - df["gt_mua_bg"]
r_patato = df[["gt_delta_mua", "cnr_patato"]].corr().iloc[0,1]
r_vm     = df[["gt_delta_mua", "cnr_viewmsot"]].corr().iloc[0,1]
print(f"\n=== Correlation of CNR with ground-truth Δµₐ ===")
print(f"Patato CNR vs Δµₐ:   r = {r_patato:.3f}")
print(f"ViewMSOT CNR vs Δµₐ: r = {r_vm:.3f}")

# -------- Plot 1: scatter of CNR vs CNR --------
fig, ax = plt.subplots(figsize=(7, 7))
mats = sorted(df["inc_material"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(mats)))
for mat, c in zip(mats, colors):
    sub = df[df["inc_material"] == mat]
    ax.scatter(sub["cnr_viewmsot"], sub["cnr_patato"], s=25, alpha=0.6, label=mat, color=c)
m = max(df["cnr_patato"].max(), df["cnr_viewmsot"].max()) * 1.05
ax.plot([0, m], [0, m], "k--", linewidth=1, label="y=x")
ax.set_xlabel("ViewMSOT CNR"); ax.set_ylabel("Patato (DAS) CNR")
ax.set_title("CNR comparison: above the line = patato wins\n"
             f"Patato wins on {(df['cnr_patato'] > df['cnr_viewmsot']).sum()}/{len(df)} samples")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_xlim(0, m); ax.set_ylim(0, m)
plt.tight_layout()
plt.savefig(ROOT / "cnr_scatter.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved cnr_scatter.png")

# -------- Plot 2: CNR vs ground-truth Δµₐ --------
fig, ax = plt.subplots(figsize=(9, 6))
for mat, c in zip(mats, colors):
    sub = df[df["inc_material"] == mat].sort_values("gt_delta_mua")
    ax.plot(sub["gt_delta_mua"], sub["cnr_patato"], "o-", color=c, alpha=0.6,
            label=f"{mat} patato", markersize=4)
    ax.plot(sub["gt_delta_mua"], sub["cnr_viewmsot"], "s--", color=c, alpha=0.4,
            label=f"{mat} ViewMSOT", markersize=4)
ax.set_xlabel("Ground-truth contrast |Δµₐ| (cm⁻¹)")
ax.set_ylabel("Reconstruction CNR")
ax.set_title(f"CNR vs ground-truth contrast\n"
             f"r(patato)={r_patato:.3f},  r(ViewMSOT)={r_vm:.3f}")
ax.legend(fontsize=7, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(ROOT / "cnr_vs_mua.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved cnr_vs_mua.png")

print("\nDone.")