# probe_weights.py
import torch
import numpy as np
from pathlib import Path

W = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\model_weights_experiment")

# 1. Look at one fold's .pt file
print("=" * 60)
print("=== fold_0/model_parameters.pt ===")
print("=" * 60)
ckpt = torch.load(W / "fold_0" / "model_parameters.pt", map_location="cpu")
print(f"Type: {type(ckpt)}")

if isinstance(ckpt, dict):
    print("\nTop-level keys:")
    for k in ckpt.keys():
        v = ckpt[k]
        if isinstance(v, torch.Tensor):
            print(f"  {k}: Tensor, shape={tuple(v.shape)}, dtype={v.dtype}")
        elif isinstance(v, dict):
            print(f"  {k}: dict with {len(v)} keys (first 3): {list(v.keys())[:3]}")
        else:
            try:
                print(f"  {k}: {type(v).__name__} = {v}")
            except Exception:
                print(f"  {k}: {type(v).__name__}")
else:
    # Probably a state_dict directly
    print(f"\nLooks like a state_dict directly. Number of tensors: {len(ckpt)}")
    print("First 5 keys:")
    for k in list(ckpt.keys())[:5]:
        v = ckpt[k]
        print(f"  {k}: shape={tuple(v.shape)}")
    print("Last 5 keys:")
    for k in list(ckpt.keys())[-5:]:
        v = ckpt[k]
        print(f"  {k}: shape={tuple(v.shape)}")

# 2. Look at the saved data.npz files
print("\n" + "=" * 60)
print("=== fold_1/data.npz ===")
print("=" * 60)
d = np.load(W / "fold_1" / "data.npz", allow_pickle=True)
print("Keys:")
for k in d.keys():
    arr = d[k]
    if arr.ndim == 0:
        try:
            val = arr.item()
            print(f"  {k}: scalar = {val!r}")
        except Exception:
            print(f"  {k}: 0-d array")
    else:
        print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, "
              f"range=[{arr.min():.4g}, {arr.max():.4g}]")

# 3. Check if there are any norm/stats files in the weights tree
print("\n" + "=" * 60)
print("=== Other files in model_weights_experiment ===")
print("=" * 60)
for p in sorted(W.rglob("*")):
    if p.is_file() and p.suffix not in (".pt", ".npz"):
        print(f"  {p.relative_to(W)}: {p.stat().st_size} bytes")