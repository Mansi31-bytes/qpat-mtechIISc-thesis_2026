# evaluate_path_c_v2.py
# Run each fold's best_model.pt on its held-out validation phantoms (v2 with 19 phantoms).
# Each phantom appears in exactly one fold's val set.
# Plus: separately evaluate ALL fold models on P20 (sanity-check phantom) and ensemble-average.

import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

DATASET_DIR = ROOT / "dataset_zavg"
WEIGHTS_DIR = ROOT / "path_c_weights_v2"
OUTPUT_FILE = ROOT / "predictions_path_c_v2.npz"
SANITY_FILE = ROOT / "predictions_p20_sanity.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FOLDS = {
    0: [1, 2, 11, 12],
    1: [3, 4, 13, 14],
    2: [5, 6, 15, 16],
    3: [7, 8, 17, 18],
    4: [9, 10, 19],
}
SANITY_PHANTOM = 20

print(f"Device: {DEVICE}")

# ---- Held-out validation evaluation ----
all_inputs_raw = []
all_pred_muas = []
all_gt_muas = []
all_segs = []
all_meta = []

with torch.no_grad():
    for fold, val_pids in FOLDS.items():
        fold_dir = WEIGHTS_DIR / f"fold_{fold}"
        stats = json.loads((fold_dir / "norm_stats.json").read_text())
        ms, ss, mm, sm = stats["mean_signal"], stats["std_signal"], stats["mean_mua"], stats["std_mua"]

        model = RegressionUNet(out_channels=2).to(DEVICE)
        model.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=DEVICE))
        model.eval()

        val_files = []
        for pid in val_pids:
            val_files += sorted(DATASET_DIR.glob(f"P{pid:02d}_wl*.npz"))
        print(f"\nFold {fold} (val phantoms {val_pids}): {len(val_files)} samples")

        for f in val_files:
            d = np.load(f, allow_pickle=True)
            raw = d["features_das"].astype(np.float32)
            normalized = (raw - ms) / ss
            x = torch.from_numpy(normalized).reshape(1, 1, 288, 288).float().to(DEVICE)
            out = model(x)
            pred_mua_z = out[0, 0].cpu().numpy()
            pred_mua_phys = pred_mua_z * sm + mm

            all_inputs_raw.append(raw)
            all_pred_muas.append(pred_mua_phys.astype(np.float32))
            all_gt_muas.append(d["mua"].astype(np.float32))
            all_segs.append(d["segmentation"].astype(np.int32))
            all_meta.append({
                "file": f.name,
                "phantom_id": int(d["phantom_id"]),
                "wavelength_nm": float(d["wavelength_nm"]),
                "bg_material": str(d["bg_material"]),
                "inc_material": str(d["inc_material"]),
                "inc_depth": str(d["inc_depth"]),
                "fold": fold,
            })

print(f"\nSaving {len(all_meta)} validation predictions to {OUTPUT_FILE}...")
np.savez_compressed(
    OUTPUT_FILE,
    raw_inputs=np.array(all_inputs_raw),
    pred_muas=np.array(all_pred_muas),
    gt_muas=np.array(all_gt_muas),
    segmentations=np.array(all_segs),
    metadata=np.array(all_meta, dtype=object),
)
print(f"  Predicted mua range: [{np.array(all_pred_muas).min():.4f}, {np.array(all_pred_muas).max():.4f}]")
print(f"  GT mua range:        [{np.array(all_gt_muas).min():.4f}, {np.array(all_gt_muas).max():.4f}]")

# ---- P20 sanity-check evaluation: ensemble of all 5 folds ----
print(f"\n--- P20 sanity-check evaluation (ensemble of 5 folds) ---")
p20_files = sorted(DATASET_DIR.glob(f"P{SANITY_PHANTOM:02d}_wl*.npz"))
print(f"Found {len(p20_files)} P20 samples")

# Load all 5 models
models_and_stats = []
with torch.no_grad():
    for fold in range(5):
        fold_dir = WEIGHTS_DIR / f"fold_{fold}"
        stats = json.loads((fold_dir / "norm_stats.json").read_text())
        m = RegressionUNet(out_channels=2).to(DEVICE)
        m.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=DEVICE))
        m.eval()
        models_and_stats.append((m, stats))

p20_inputs = []
p20_pred_muas = []
p20_gt_muas = []
p20_segs = []
p20_meta = []

with torch.no_grad():
    for f in p20_files:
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
        # Average across the 5 ensemble members
        pred_mean = np.mean(ensemble_preds, axis=0).astype(np.float32)

        p20_inputs.append(raw)
        p20_pred_muas.append(pred_mean)
        p20_gt_muas.append(d["mua"].astype(np.float32))
        p20_segs.append(d["segmentation"].astype(np.int32))
        p20_meta.append({
            "file": f.name,
            "phantom_id": int(d["phantom_id"]),
            "wavelength_nm": float(d["wavelength_nm"]),
            "bg_material": str(d["bg_material"]),
            "inc_material": str(d["inc_material"]),
        })

print(f"\nSaving P20 predictions (ensemble) to {SANITY_FILE}")
np.savez_compressed(
    SANITY_FILE,
    raw_inputs=np.array(p20_inputs),
    pred_muas=np.array(p20_pred_muas),
    gt_muas=np.array(p20_gt_muas),
    segmentations=np.array(p20_segs),
    metadata=np.array(p20_meta, dtype=object),
)
print(f"  P20 predicted mua range: [{np.array(p20_pred_muas).min():.4f}, {np.array(p20_pred_muas).max():.4f}]")
print(f"  P20 GT mua (uniform background, all wavelengths): "
      f"[{np.array(p20_gt_muas).min():.4f}, {np.array(p20_gt_muas).max():.4f}]")
print(f"\nDone.")