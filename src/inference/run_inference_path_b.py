# run_inference_path_b.py
# Path B: rescale your features_das to match paper's input distribution before normalization.
# Tests whether zero-shot failure is due to distribution mismatch.

import sys
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

DATASET_DIR = ROOT / "dataset"
WEIGHTS_DIR = ROOT / "model_weights_experiment"
NORM_STATS_FILE = ROOT / "norm_stats.json"
OUTPUT_FILE = ROOT / "predictions_path_b.npz"
DEVICE = torch.device("cpu")

# Paper's normalization stats
stats = json.loads(NORM_STATS_FILE.read_text())
PAPER_MEAN = stats["mean_signal"]   # 244.15
PAPER_STD = stats["std_signal"]     # 195.61
mean_mua = stats["mean_mua"]
std_mua = stats["std_mua"]
mean_fluence = stats["mean_fluence"]
std_fluence = stats["std_fluence"]

# ---- Compute YOUR data's statistics (one pass over all samples) ----
sample_files = sorted(DATASET_DIR.glob("P*_z*_wl*.npz"))
print(f"Computing your data's statistics from {len(sample_files)} samples...")
all_pixels = []
for f in sample_files:
    d = np.load(f)
    all_pixels.append(d["features_das"].flatten())
all_pixels = np.concatenate(all_pixels)
YOUR_MEAN = float(all_pixels.mean())
YOUR_STD = float(all_pixels.std())
print(f"  Your data: mean={YOUR_MEAN:.4f}, std={YOUR_STD:.4f}")
print(f"  Paper:     mean={PAPER_MEAN:.4f}, std={PAPER_STD:.4f}")
print(f"  Rescale formula: x_paper = (x_yours - {YOUR_MEAN:.2f}) * ({PAPER_STD:.2f}/{YOUR_STD:.2f}) + {PAPER_MEAN:.2f}")

# ---- Load the 5 fold models ----
models = []
for fold in range(5):
    pt = WEIGHTS_DIR / f"fold_{fold}" / "model_parameters.pt"
    ckpt = torch.load(pt, map_location=DEVICE)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = RegressionUNet(out_channels=2)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    models.append(model)
print(f"Loaded {len(models)} models.\n")

# ---- Inference loop ----
all_inputs_raw = []
all_inputs_rescaled = []
all_pred_muas = []
all_pred_fluences = []
all_gt_muas = []
all_segs = []
all_meta = []

with torch.no_grad():
    for i, f in enumerate(sample_files):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  [{i+1}/{len(sample_files)}] {f.name}")
        d = np.load(f, allow_pickle=True)
        raw = d["features_das"].astype(np.float32)

        # Step 1: rescale your image to paper's distribution
        rescaled = (raw - YOUR_MEAN) * (PAPER_STD / YOUR_STD) + PAPER_MEAN

        # Step 2: apply paper's normalization (which was used during training)
        normalized = (rescaled - PAPER_MEAN) / PAPER_STD

        x = torch.from_numpy(normalized).reshape(1, 1, 288, 288).float().to(DEVICE)

        ensemble_mua = []
        ensemble_fluence = []
        for model in models:
            out = model(x)
            ensemble_mua.append(out[0, 0].cpu().numpy())
            ensemble_fluence.append(out[0, 1].cpu().numpy())

        pred_mua_z = np.mean(ensemble_mua, axis=0)
        pred_flu_z = np.mean(ensemble_fluence, axis=0)
        pred_mua = pred_mua_z * std_mua + mean_mua
        pred_flu = pred_flu_z * std_fluence + mean_fluence

        all_inputs_raw.append(raw)
        all_inputs_rescaled.append(rescaled)
        all_pred_muas.append(pred_mua.astype(np.float32))
        all_pred_fluences.append(pred_flu.astype(np.float32))
        all_gt_muas.append(d["mua"].astype(np.float32))
        all_segs.append(d["segmentation"].astype(np.int32))
        all_meta.append({
            "file": f.name,
            "phantom_id": int(d["phantom_id"]),
            "z_idx": int(d["z_idx"]),
            "wavelength_nm": float(d["wavelength_nm"]),
            "bg_material": str(d["bg_material"]),
            "inc_material": str(d["inc_material"]),
            "inc_depth": str(d["inc_depth"]),
        })

print(f"\nSaving to {OUTPUT_FILE}...")
np.savez_compressed(
    OUTPUT_FILE,
    raw_inputs=np.array(all_inputs_raw),
    rescaled_inputs=np.array(all_inputs_rescaled),
    pred_muas=np.array(all_pred_muas),
    pred_fluences=np.array(all_pred_fluences),
    gt_muas=np.array(all_gt_muas),
    segmentations=np.array(all_segs),
    metadata=np.array(all_meta, dtype=object),
    your_mean=YOUR_MEAN,
    your_std=YOUR_STD,
    paper_mean=PAPER_MEAN,
    paper_std=PAPER_STD,
)
print(f"Done. Predicted µₐ range: [{np.array(all_pred_muas).min():.4f}, {np.array(all_pred_muas).max():.4f}]")
print(f"GT µₐ range:        [{np.array(all_gt_muas).min():.4f}, {np.array(all_gt_muas).max():.4f}]")