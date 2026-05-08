# diagnose_analyze.py
print("Step 1: imports...")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
print("  imports OK")

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")

print("Step 2: loading predictions.npz...")
P_A = np.load(ROOT / "predictions.npz", allow_pickle=True)
print(f"  loaded; pred_muas shape = {P_A['pred_muas'].shape}")

print("Step 3: loading predictions_path_b.npz...")
P_B = np.load(ROOT / "predictions_path_b.npz", allow_pickle=True)
print(f"  loaded; pred_muas shape = {P_B['pred_muas'].shape}")

print("Step 4: collapsing Path A samples...")
def collapse(P, label):
    rows = []
    n = len(P["metadata"])
    for i, m in enumerate(P["metadata"]):
        if i % 200 == 0:
            print(f"    {label}: {i}/{n}")
        seg = P["segmentations"][i]
        pred = P["pred_muas"][i]
        gt = P["gt_muas"][i]
        if (seg == 1).any() and (seg == 2).any():
            rows.append({
                "phantom_id": int(m["phantom_id"]),
                "wavelength": float(m["wavelength_nm"]),
                "inc_material": str(m["inc_material"]),
                "gt_inc": float(gt[seg == 2].mean()),
                "gt_bg": float(gt[seg == 1].mean()),
                "pred_inc": float(np.median(pred[seg == 2])),
                "pred_bg": float(np.median(pred[seg == 1])),
            })
    df = pd.DataFrame(rows)
    return df.groupby(["phantom_id","wavelength","inc_material"], as_index=False).agg(
        gt_inc=("gt_inc","mean"), gt_bg=("gt_bg","mean"),
        pred_inc=("pred_inc","mean"), pred_bg=("pred_bg","mean"))

df_a = collapse(P_A, "A")
print(f"  Path A done: {len(df_a)} rows")

print("Step 5: collapsing Path B samples...")
df_b = collapse(P_B, "B")
print(f"  Path B done: {len(df_b)} rows")

print("\nStep 6: computing metrics...")
def metrics(df, region):
    gt = df[f"gt_{region}"].values
    pr = df[f"pred_{region}"].values
    valid = np.isfinite(gt) & np.isfinite(pr)
    gt, pr = gt[valid], pr[valid]
    ss_res = np.sum((gt-pr)**2); ss_tot = np.sum((gt-gt.mean())**2)
    return {
        "MAE": float(np.abs(pr-gt).mean()),
        "median_rel_err": float(np.median(np.abs(pr-gt)/(gt+1e-9))),
        "R2": 1 - ss_res/ss_tot if ss_tot > 0 else np.nan,
        "ratio": float(np.mean(pr/(gt+1e-9))),
    }

print("\n" + "="*70)
print(f"Path A INC: {metrics(df_a, 'inc')}")
print(f"Path B INC: {metrics(df_b, 'inc')}")
print(f"Path A BG : {metrics(df_a, 'bg')}")
print(f"Path B BG : {metrics(df_b, 'bg')}")
print("="*70)
print("\nDone. (Skipping plot to keep it fast.)")