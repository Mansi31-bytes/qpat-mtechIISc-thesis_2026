# evaluate_path_c.py
# Run each fold's best_model.pt on its held-out validation phantoms.
# Each phantom appears in exactly one fold's val set, so each gets one prediction.

import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

DATASET_DIR = ROOT / "dataset_zavg"
WEIGHTS_DIR = ROOT / "path_c_weights"
OUTPUT_FILE = ROOT / "predictions_path_c.npz"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Same fold split as training
FOLDS = {0: [1, 2], 1: [3, 4], 2: [5, 6], 3: [7, 8], 4: [9, 10]}

print(f"Device: {DEVICE}")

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

        # Load model
        model = RegressionUNet(out_channels=2).to(DEVICE)
        model.load_state_dict(torch.load(fold_dir / "best_model.pt", map_location=DEVICE))
        model.eval()

        # Process each val phantom × wavelength
        val_files = []
        for pid in val_pids:
            val_files += sorted(DATASET_DIR.glob(f"P{pid:02d}_wl*.npz"))
        print(f"\nFold {fold} (val phantoms {val_pids}): {len(val_files)} samples")

        for f in val_files:
            d = np.load(f, allow_pickle=True)
            raw = d["features_das"].astype(np.float32)
            normalized = (raw - ms) / ss
            x = torch.from_numpy(normalized).reshape(1, 1, 288, 288).float().to(DEVICE)

            out = model(x)                                       # (1, 2, 288, 288)
            pred_mua_z = out[0, 0].cpu().numpy()
            pred_mua_phys = pred_mua_z * sm + mm                 # de-normalize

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

print(f"\nSaving {len(all_meta)} predictions to {OUTPUT_FILE}...")
np.savez_compressed(
    OUTPUT_FILE,
    raw_inputs=np.array(all_inputs_raw),
    pred_muas=np.array(all_pred_muas),
    gt_muas=np.array(all_gt_muas),
    segmentations=np.array(all_segs),
    metadata=np.array(all_meta, dtype=object),
)
print(f"Done. Predicted µₐ range: [{np.array(all_pred_muas).min():.4f}, {np.array(all_pred_muas).max():.4f}]")
print(f"GT µₐ range:        [{np.array(all_gt_muas).min():.4f}, {np.array(all_gt_muas).max():.4f}]")