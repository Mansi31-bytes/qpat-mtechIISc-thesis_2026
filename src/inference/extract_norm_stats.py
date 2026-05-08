# extract_norm_stats.py
import numpy as np
from pathlib import Path

W = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\model_weights_experiment")

all_inputs = []
all_muas = []
all_fluences = []

for fold in range(5):
    f = W / f"fold_{fold}" / "data.npz"
    if not f.exists():
        continue
    d = np.load(f)
    all_inputs.append(d["gt_inputs"].flatten())
    all_muas.append(d["gt_muas"].flatten())
    all_fluences.append(d["gt_fluences"].flatten())

all_inputs = np.concatenate(all_inputs)
all_muas = np.concatenate(all_muas)
all_fluences = np.concatenate(all_fluences)

print("=== Normalization stats (from paper's saved validation data) ===")
print(f"mean_signal  = {all_inputs.mean():.6f}")
print(f"std_signal   = {all_inputs.std():.6f}")
print()
print(f"mean_mua     = {all_muas.mean():.6f}")
print(f"std_mua      = {all_muas.std():.6f}")
print()
print(f"mean_fluence = {all_fluences.mean():.6f}")
print(f"std_fluence  = {all_fluences.std():.6f}")
print()
print("Save these — the inference script needs them.")

# Save to a json file for the inference script
import json
stats = {
    "mean_signal": float(all_inputs.mean()),
    "std_signal": float(all_inputs.std()),
    "mean_mua": float(all_muas.mean()),
    "std_mua": float(all_muas.std()),
    "mean_fluence": float(all_fluences.mean()),
    "std_fluence": float(all_fluences.std()),
}
out = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\norm_stats.json")
out.write_text(json.dumps(stats, indent=2))
print(f"\nSaved to {out}")