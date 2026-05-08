# evaluate_test_phantoms.py
# Evaluate the trained Path C v2 ensemble (5 folds) on the 4 test phantoms.
# Each test phantom + wavelength is run through all 5 fold models and ensemble-averaged.
# Saves predictions and produces summary plot + CSV.

import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

DATASET_DIR = ROOT / "dataset_test"
WEIGHTS_DIR = ROOT / "path_c_weights_v2"
OUTPUT_FILE = ROOT / "predictions_test_phantoms.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")

test_files = sorted(DATASET_DIR.glob("T*_wl*.npz"))
print(f"Found {len(test_files)} test samples in {DATASET_DIR}")

# Load all 5 fold models + their normalization stats
models_and_stats = []
with torch.no_grad():
    for fold in range(5):
        fold_dir = WEIGHTS_DIR / f"fold_{fold}"
        stats = json.loads((fold_dir / "norm_stats.json").read_text())
        m = RegressionUNet(out_channels=2).to(DEVICE)
        m.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=DEVICE))
        m.eval()
        models_and_stats.append((m, stats))
        print(f"  Loaded fold_{fold} weights and stats")

# Run inference: ensemble across 5 folds for each test sample
test_inputs = []
test_pred_muas = []   # ensemble mean
test_pred_stds = []   # ensemble std (uncertainty proxy)
test_gt_muas = []
test_segs = []
test_meta = []

with torch.no_grad():
    for f in test_files:
        d = np.load(f, allow_pickle=True)
        raw = d["features_das"].astype(np.float32)
        ensemble_preds = []
        for model, stats in models_and_stats:
            ms, ss, mm, sm = stats["mean_signal"], stats["std_signal"], stats["mean_mua"], stats["std_mua"]
            normalized = (raw - ms) / ss
            x = torch.from_numpy(normalized).reshape(1, 1, 288, 288).float().to(DEVICE)
            out = model(x)
            pred_z = out[0, 0].cpu().numpy()
            ensemble_preds.append(pred_z * sm + mm)
        ensemble = np.array(ensemble_preds, dtype=np.float32)
        pred_mean = ensemble.mean(axis=0)
        pred_std  = ensemble.std(axis=0)

        test_inputs.append(raw)
        test_pred_muas.append(pred_mean)
        test_pred_stds.append(pred_std)
        test_gt_muas.append(d["mua"].astype(np.float32))
        test_segs.append(d["segmentation"].astype(np.int32))
        test_meta.append({
            "file": f.name,
            "phantom_id": str(d["phantom_id"]),
            "wavelength_nm": float(d["wavelength_nm"]),
            "bg_material": str(d["bg_material"]),
            "inc_material": str(d["inc_material"]),
        })

print(f"\nSaving {len(test_meta)} test predictions to {OUTPUT_FILE}")
np.savez_compressed(
    OUTPUT_FILE,
    raw_inputs=np.array(test_inputs),
    pred_muas=np.array(test_pred_muas),
    pred_stds=np.array(test_pred_stds),
    gt_muas=np.array(test_gt_muas),
    segmentations=np.array(test_segs),
    metadata=np.array(test_meta, dtype=object),
)

# ---- Per-phantom summary ----
rows = []
for i, m in enumerate(test_meta):
    seg = test_segs[i]
    bm = (seg == 1)
    im = (seg == 2)
    if bm.any() and im.any():
        rows.append({
            "phantom_id": m["phantom_id"],
            "wavelength_nm": m["wavelength_nm"],
            "inc_material": m["inc_material"],
            "gt_inc": float(test_gt_muas[i][im].mean()),
            "gt_bg":  float(test_gt_muas[i][bm].mean()),
            "pred_inc_median": float(np.median(test_pred_muas[i][im])),
            "pred_inc_mean":   float(test_pred_muas[i][im].mean()),
            "pred_inc_std":    float(test_pred_stds[i][im].mean()),
            "pred_bg_median":  float(np.median(test_pred_muas[i][bm])),
        })
df = pd.DataFrame(rows)
df["abs_error"] = np.abs(df["pred_inc_median"] - df["gt_inc"])
df["rel_error_pct"] = (df["abs_error"] / df["gt_inc"]) * 100

OUT_CSV = ROOT / "test_phantoms_per_wl.csv"
df.to_csv(OUT_CSV, index=False)
print(f"\nSaved per-wavelength CSV: {OUT_CSV.name}")

# ---- Print per-phantom summary at 800 nm and aggregated ----
print("\n" + "=" * 96)
print("Test phantoms @ 800 nm (single wavelength):")
print("=" * 96)
for _, r in df[df["wavelength_nm"] == 800].iterrows():
    print(f"  {r['phantom_id']} (INC={r['inc_material']}): "
          f"GT inc={r['gt_inc']:.3f}  Pred inc median={r['pred_inc_median']:.3f}  "
          f"abs err={r['abs_error']:.3f}  rel err={r['rel_error_pct']:.1f}%  "
          f"ensemble std={r['pred_inc_std']:.3f}")

print("\n" + "=" * 96)
print("Test phantoms aggregated across 21 wavelengths:")
print("=" * 96)
for tid in df["phantom_id"].unique():
    sub = df[df["phantom_id"] == tid]
    inc_mat = sub["inc_material"].iloc[0]
    n = len(sub)
    abs_err_med = sub["abs_error"].median()
    rel_err_med = sub["rel_error_pct"].median()
    gt_max = sub["gt_inc"].max()
    pred_max = sub["pred_inc_median"].max()
    print(f"  {tid} (INC={inc_mat}): n={n} wls, "
          f"GT_max={gt_max:.3f}, Pred_max={pred_max:.3f}, "
          f"median abs err={abs_err_med:.3f}, median rel err={rel_err_med:.1f}%")

# ---- Comparison: T1 vs INC_3 in training (P05) ----
print("\n" + "=" * 96)
print("Reproducibility check: T1 (INC_21, 30 µL ICG) should match P05/P06 (INC_3, also 30 µL):")
print("=" * 96)
train_pred = np.load(ROOT / "predictions_path_c_v2.npz", allow_pickle=True)
train_pred_muas = train_pred["pred_muas"]
train_segs = train_pred["segmentations"]
train_meta = train_pred["metadata"]

for j, mm in enumerate(train_meta):
    if int(mm["phantom_id"]) in [5, 6] and float(mm["wavelength_nm"]) == 800.0:
        sg = train_segs[j]
        pred_inc = float(np.median(train_pred_muas[j][sg == 2]))
        print(f"  P{int(mm['phantom_id']):02d} (INC_3 = 30 µL ICG) @ 800 nm: pred = {pred_inc:.3f} cm-1")

t1_800 = df[(df["phantom_id"] == "T1") & (df["wavelength_nm"] == 800)]
if len(t1_800):
    print(f"  T1 (INC_21 = 30 µL ICG) @ 800 nm: pred = {t1_800.iloc[0]['pred_inc_median']:.3f} cm-1")

# ---- Comparison: T1 vs T3 (same recipe, T3 off-center) ----
print("\n" + "=" * 96)
print("Position invariance: T1 (centered) vs T3 (off-center), same recipe:")
print("=" * 96)
for tid in ["T1", "T3"]:
    sub = df[(df["phantom_id"] == tid) & (df["wavelength_nm"] == 800)]
    if len(sub):
        r = sub.iloc[0]
        print(f"  {tid}: pred inc median = {r['pred_inc_median']:.3f}  "
              f"(GT = {r['gt_inc']:.3f}, abs err = {r['abs_error']:.3f})")

# ---- Plot: predicted vs GT mua across wavelengths, per phantom ----
fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
test_phantom_ids = ["T1", "T2", "T3", "T4"]
descriptions = {
    "T1": "T1: 30 µL, centered\n(matches INC_3 recipe)",
    "T2": "T2: 60 µL, centered\n(high extrapolation)",
    "T3": "T3: 30 µL, off-center\n(position test)",
    "T4": "T4: 3 µL, centered\n(low-end / inversion)",
}
for ax, tid in zip(axes, test_phantom_ids):
    sub = df[df["phantom_id"] == tid].sort_values("wavelength_nm")
    if len(sub) == 0:
        continue
    ax.plot(sub["wavelength_nm"], sub["gt_inc"], "k-", linewidth=2, label="DIS GT (inclusion)")
    ax.fill_between(sub["wavelength_nm"],
                    sub["pred_inc_median"] - sub["pred_inc_std"],
                    sub["pred_inc_median"] + sub["pred_inc_std"],
                    color="C1", alpha=0.25, label="Pred ± ensemble std")
    ax.plot(sub["wavelength_nm"], sub["pred_inc_median"], "C1o-", markersize=4, label="Pred median (ensemble)")
    ax.plot(sub["wavelength_nm"], sub["gt_bg"], "C2--", linewidth=1, alpha=0.7, label="DIS GT (background)")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_title(descriptions.get(tid, tid), fontsize=10)
    ax.grid(alpha=0.3)
    if tid == "T1":
        ax.set_ylabel("µa (cm-1)")
        ax.legend(fontsize=8, loc="upper left")

plt.suptitle("Test phantoms: predicted µa vs DIS-measured µa across wavelengths (Path C v2 ensemble)",
             fontsize=12)
plt.tight_layout()
plt.savefig(ROOT / "test_phantoms_predictions.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"\nSaved: test_phantoms_predictions.png")

# ---- Plot: input + GT + Predicted maps for each test phantom @ 800 nm ----
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
for col, tid in enumerate(test_phantom_ids):
    found = None
    for j, m in enumerate(test_meta):
        if m["phantom_id"] == tid and abs(m["wavelength_nm"] - 800) < 5:
            found = j
            break
    if found is None:
        continue
    inp = test_inputs[found]
    gt = test_gt_muas[found]
    pred = test_pred_muas[found]
    seg = test_segs[found]
    inc_gt = float(gt[seg == 2].mean()) if (seg == 2).any() else 0
    inc_pred = float(np.median(pred[seg == 2])) if (seg == 2).any() else 0

    axes[0, col].imshow(inp, cmap="gray")
    axes[0, col].axis("off")
    axes[0, col].set_title(f"{tid}: input @ 800 nm\n({test_meta[found]['inc_material']})", fontsize=10)

    axes[1, col].imshow(gt, cmap="hot", vmin=0, vmax=2)
    axes[1, col].axis("off")
    axes[1, col].set_title(f"GT µa = {inc_gt:.3f}", fontsize=10)

    axes[2, col].imshow(pred, cmap="hot", vmin=0, vmax=2)
    axes[2, col].axis("off")
    axes[2, col].set_title(f"Predicted µa = {inc_pred:.3f}", fontsize=10)

plt.suptitle("Test phantom predictions @ 800 nm (Path C v2 ensemble)", fontsize=14)
plt.tight_layout()
plt.savefig(ROOT / "test_phantoms_maps_800nm.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved: test_phantoms_maps_800nm.png")

print("\nDone.")