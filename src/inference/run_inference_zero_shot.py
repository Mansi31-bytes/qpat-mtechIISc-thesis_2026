# run_inference_zero_shot.py
# Experiment A: zero-shot inference using paper's pre-trained weights on your phantoms.

import sys
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# Make the paper's repo importable
ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

# -------- CONFIG --------
DATASET_DIR = ROOT / "dataset"
WEIGHTS_DIR = ROOT / "model_weights_experiment"
NORM_STATS_FILE = ROOT / "norm_stats.json"
OUTPUT_FILE = ROOT / "predictions.npz"
DEVICE = torch.device("cpu")
# ------------------------

# Load normalization stats
stats = json.loads(NORM_STATS_FILE.read_text())
mean_signal = stats["mean_signal"]
std_signal = stats["std_signal"]
mean_mua = stats["mean_mua"]
std_mua = stats["std_mua"]
mean_fluence = stats["mean_fluence"]
std_fluence = stats["std_fluence"]
print(f"Loaded normalization stats:")
print(f"  signal: mean={mean_signal:.4f}, std={std_signal:.4f}")
print(f"  mua:    mean={mean_mua:.4f}, std={std_mua:.4f}")
print(f"  fluence:mean={mean_fluence:.6f}, std={std_fluence:.6f}\n")

# Load the 5 fold models
# Load the 5 fold models — handle both wrapped checkpoints and raw state_dicts
models = []
for fold in range(5):
    pt = WEIGHTS_DIR / f"fold_{fold}" / "model_parameters.pt"
    if not pt.exists():
        raise FileNotFoundError(f"Missing weight file: {pt}")
    ckpt = torch.load(pt, map_location=DEVICE)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        epoch_info = f"(epoch {ckpt.get('epoch', '?')})"
    else:
        state_dict = ckpt
        epoch_info = "(raw state_dict)"

    model = RegressionUNet(out_channels=2)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    models.append(model)
    print(f"Loaded fold_{fold}/model_parameters.pt {epoch_info}")

# Discover sample files (sorted for reproducibility)
sample_files = sorted(DATASET_DIR.glob("P*_z*_wl*.npz"))
print(f"\nFound {len(sample_files)} samples to evaluate.")

# Run inference
all_inputs_raw = []          # raw input images (un-normalized)
all_predicted_muas = []      # predicted µₐ in physical units (cm⁻¹)
all_predicted_fluences = []  # predicted fluence (de-normalized)
all_gt_muas = []
all_segmentations = []
all_metadata = []

with torch.no_grad():
    for i, f in enumerate(sample_files):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  [{i+1}/{len(sample_files)}] {f.name}")

        d = np.load(f, allow_pickle=True)
        raw_input = d["features_das"].astype(np.float32)
        gt_mua = d["mua"].astype(np.float32)
        seg = d["segmentation"].astype(np.int32)

        # Normalize input the same way the paper does
        normalized = (raw_input - mean_signal) / std_signal
        input_tensor = torch.from_numpy(normalized).reshape(1, 1, 288, 288).float().to(DEVICE)

        # Run all 5 fold models, collect predictions in z-scored space
        ensemble_mua = []
        ensemble_fluence = []
        for model in models:
            output = model(input_tensor)   # shape: (1, 2, 288, 288)
            ensemble_mua.append(output[0, 0].cpu().numpy())
            ensemble_fluence.append(output[0, 1].cpu().numpy())

        # Average across folds
        mean_mua_pred_z = np.mean(ensemble_mua, axis=0)
        mean_fluence_pred_z = np.mean(ensemble_fluence, axis=0)

        # De-normalize back to physical units
        pred_mua_physical = mean_mua_pred_z * std_mua + mean_mua
        pred_fluence_physical = mean_fluence_pred_z * std_fluence + mean_fluence

        all_inputs_raw.append(raw_input)
        all_predicted_muas.append(pred_mua_physical.astype(np.float32))
        all_predicted_fluences.append(pred_fluence_physical.astype(np.float32))
        all_gt_muas.append(gt_mua)
        all_segmentations.append(seg)
        all_metadata.append({
            "file": f.name,
            "phantom_id": int(d["phantom_id"]),
            "z_idx": int(d["z_idx"]),
            "wavelength_nm": float(d["wavelength_nm"]),
            "bg_material": str(d["bg_material"]),
            "inc_material": str(d["inc_material"]),
            "inc_depth": str(d["inc_depth"]),
        })

print(f"\nFinished inference. Saving to {OUTPUT_FILE}...")

np.savez_compressed(
    OUTPUT_FILE,
    raw_inputs=np.array(all_inputs_raw),
    pred_muas=np.array(all_predicted_muas),
    pred_fluences=np.array(all_predicted_fluences),
    gt_muas=np.array(all_gt_muas),
    segmentations=np.array(all_segmentations),
    metadata=np.array(all_metadata, dtype=object),
)
print(f"Done. Predictions shape: {np.array(all_predicted_muas).shape}")
print(f"  Predicted µₐ range: [{np.array(all_predicted_muas).min():.4f}, {np.array(all_predicted_muas).max():.4f}]")
print(f"  GT µₐ range:        [{np.array(all_gt_muas).min():.4f}, {np.array(all_gt_muas).max():.4f}]")