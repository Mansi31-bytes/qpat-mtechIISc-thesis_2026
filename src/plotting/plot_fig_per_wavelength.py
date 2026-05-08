# plot_fig_per_wavelength.py
# Per-wavelength prediction accuracy across the 700-900 nm range.
# Demonstrates that the network performs equally well across all wavelengths,
# not just at the ICG absorption peak.
#
# Two panels:
#   (a) Median relative error vs wavelength (validation phantoms)
#   (b) Median relative error vs wavelength (test phantoms ensemble)
#
# Run from project root:  python plot_fig_per_wavelength.py
# Output: fig_per_wavelength_accuracy.png

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
VAL_PRED   = ROOT / "predictions_path_c_v2.npz"
TEST_PRED  = ROOT / "predictions_test_phantoms.npz"
OUT_PATH   = ROOT / "fig_per_wavelength_accuracy.png"


def load_predictions(npz_path):
    """Load predictions and compute per-(sample, wavelength) inclusion errors."""
    if not npz_path.exists():
        return None
    d = np.load(npz_path, allow_pickle=True)
    metadata = d["metadata"]
    pred_muas = d["pred_muas"]
    gt_muas   = d["gt_muas"]
    segs      = d["segmentations"]

    rows = []
    for i, m in enumerate(metadata):
        m_dict = m if isinstance(m, dict) else m.item() if hasattr(m, "item") else dict(m)
        wl = float(m_dict["wavelength_nm"])
        seg = segs[i]
        bm = (seg == 1)
        im = (seg == 2)
        if not bm.any() or not im.any():
            continue
        gt_inc = float(gt_muas[i][im].mean())
        pred_inc = float(np.median(pred_muas[i][im]))
        rel_err = abs(pred_inc - gt_inc) / gt_inc * 100.0
        rows.append({"wavelength_nm": wl, "rel_err_pct": rel_err,
                     "phantom_id": str(m_dict.get("phantom_id", "?"))})
    return rows


# --- Load both datasets ---
val_rows = load_predictions(VAL_PRED)
test_rows = load_predictions(TEST_PRED)

if val_rows is None and test_rows is None:
    print(f"ERROR: neither {VAL_PRED.name} nor {TEST_PRED.name} found.")
    print("Make sure you have run evaluate_path_c_v2.py and evaluate_test_phantoms.py")
    sys.exit(1)

# Determine subplot count
n_panels = sum(x is not None for x in [val_rows, test_rows])
fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5), sharey=True)
if n_panels == 1:
    axes = [axes]

panel_idx = 0

# --- Panel (a): validation set ---
if val_rows is not None:
    ax = axes[panel_idx]
    panel_idx += 1
    print(f"Validation set: {len(val_rows)} (phantom, wavelength) samples")
    wavelengths = sorted(set(r["wavelength_nm"] for r in val_rows))
    median_err = []
    iqr_low, iqr_high = [], []
    for wl in wavelengths:
        errs = [r["rel_err_pct"] for r in val_rows if r["wavelength_nm"] == wl]
        median_err.append(np.median(errs))
        iqr_low.append(np.percentile(errs, 25))
        iqr_high.append(np.percentile(errs, 75))

    median_err = np.array(median_err)
    ax.fill_between(wavelengths, iqr_low, iqr_high, color="#1f77b4", alpha=0.2,
                    label="Interquartile range (25-75%)")
    ax.plot(wavelengths, median_err, "o-", color="#1f77b4", linewidth=2,
            markersize=5, label="Median relative error")

    # Reference line at overall median
    overall = np.median([r["rel_err_pct"] for r in val_rows])
    ax.axhline(overall, color="grey", linestyle=":", linewidth=1.2,
               label=f"Overall median = {overall:.1f}%")

    # Mark ICG peak
    ax.axvline(800, color="orange", linestyle="--", linewidth=1, alpha=0.6)
    ax.text(800, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 50,
            "ICG peak\n800 nm", ha="center", va="top", fontsize=9, color="orange")

    ax.set_xlabel("Wavelength (nm)", fontsize=11)
    ax.set_ylabel("Median relative error (%)", fontsize=11)
    ax.set_title("(a) Validation set (19 phantoms, 5-fold cross-validation)",
                 fontsize=11)
    ax.set_xlim(700, 900)
    ax.set_ylim(0, max(70, max(iqr_high) * 1.1))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# --- Panel (b): test phantoms ---
if test_rows is not None:
    ax = axes[panel_idx]
    panel_idx += 1
    print(f"Test set: {len(test_rows)} (phantom, wavelength) samples")
    wavelengths = sorted(set(r["wavelength_nm"] for r in test_rows))
    median_err = []
    per_phantom_err = {}
    for wl in wavelengths:
        errs = [r["rel_err_pct"] for r in test_rows if r["wavelength_nm"] == wl]
        median_err.append(np.median(errs))
        for r in test_rows:
            if r["wavelength_nm"] == wl:
                per_phantom_err.setdefault(r["phantom_id"], {})[wl] = r["rel_err_pct"]

    # Plot per-phantom traces (light)
    test_colors = {"T1": "#1f77b4", "T2": "#ff7f0e",
                   "T3": "#2ca02c", "T4": "#d62728"}
    for tid in sorted(per_phantom_err.keys()):
        wls_pt = sorted(per_phantom_err[tid].keys())
        errs_pt = [per_phantom_err[tid][w] for w in wls_pt]
        ax.plot(wls_pt, errs_pt, "o-", color=test_colors.get(tid, "grey"),
                linewidth=1.5, markersize=4, alpha=0.85, label=f"{tid}")

    # Median across phantoms (bold)
    ax.plot(wavelengths, median_err, "k-", linewidth=2.5, alpha=0.9,
            label="Median across T1-T4")

    overall = np.median([r["rel_err_pct"] for r in test_rows])
    ax.axhline(overall, color="grey", linestyle=":", linewidth=1.2,
               label=f"Overall median = {overall:.1f}%")

    # Mark ICG peak
    ax.axvline(800, color="orange", linestyle="--", linewidth=1, alpha=0.6)

    ax.set_xlabel("Wavelength (nm)", fontsize=11)
    ax.set_title("(b) Test set (4 phantoms, ensemble of 5-fold network)",
                 fontsize=11)
    ax.set_xlim(700, 900)
    ax.set_ylim(0, max(70, max(median_err) * 1.5))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9, ncol=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("Per-wavelength prediction accuracy (Configuration C)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"\nSaved: {OUT_PATH}")