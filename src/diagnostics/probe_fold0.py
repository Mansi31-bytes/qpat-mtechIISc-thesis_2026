# probe_fold0.py
import torch
from pathlib import Path

W = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\model_weights_experiment")

for fold in range(5):
    pt = W / f"fold_{fold}" / "model_parameters.pt"
    ckpt = torch.load(pt, map_location="cpu")
    print(f"\n=== fold_{fold} ===")
    print(f"  Type: {type(ckpt).__name__}")
    if isinstance(ckpt, dict):
        print(f"  Keys: {list(ckpt.keys())[:8]}")
        # Check if it looks like a state_dict directly (keys are layer names)
        sample_key = list(ckpt.keys())[0]
        if isinstance(ckpt[sample_key], torch.Tensor):
            print(f"  Looks like a raw state_dict (keys are layer names)")
        else:
            print(f"  Looks like a wrapped checkpoint")
            for k, v in ckpt.items():
                if isinstance(v, torch.Tensor):
                    print(f"    {k}: Tensor shape={tuple(v.shape)}")
                elif isinstance(v, dict):
                    print(f"    {k}: dict with {len(v)} keys")
                else:
                    print(f"    {k}: {type(v).__name__}")