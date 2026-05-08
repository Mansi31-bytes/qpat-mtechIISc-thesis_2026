# analyze_path_b_fast.py
print("Loading...")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")

def load_and_collapse(path, label):
    print(f"  {label}: loading {path.name}")
    P = np.load(path, allow_pickle=True)
    # Force into memory (np.load with .npz uses lazy loading)
    pred = np.asarray(P["pred_muas"])     # (1218, 288, 288)
    gt   = np.asarray(P["gt_muas"])
    seg  = np.asarray(P["segmentations"])
    meta = P["metadata"]
    print(f"  {label}: arrays loaded, computing per-region stats...")

    bg_mask = (seg == 1)
    inc_mask = (seg == 2)
    n = len(meta)

    rows = []
    for i in range(n):
        bm = bg_mask[i]; im = inc_mask[i]
        if not (bm.any() and im.any()):
            continue
        m = meta[i]
        rows.append({
            "phantom_id": int(m["phantom_id"]),
            "wavelength": float(m["wavelength_nm"]),
            "inc_material": str(m["inc_material"]),
            "gt_inc":   float(gt[i][im].mean()),
            "gt_bg":    float(gt[i][bm].mean()),
            "pred_inc": float(np.median(pred[i][im])),
            "pred_bg":  float(np.median(pred[i][bm])),
        })
    df = pd.DataFrame(rows)
    print(f"  {label}: {len(df)} rows, collapsing across z...")
    return df.groupby(["phantom_id","wavelength","inc_material"], as_index=False).agg(
        gt_inc=("gt_inc","mean"), gt_bg=("gt_bg","mean"),
        pred_inc=("pred_inc","mean"), pred_bg=("pred_bg","mean"))

df_a = load_and_collapse(ROOT / "predictions.npz", "Path A")
df_b = load_and_collapse(ROOT / "predictions_path_b.npz", "Path B")

def metrics(df, region):
    gt = df[f"gt_{region}"].values
    pr = df[f"pred_{region}"].values
    valid = np.isfinite(gt) & np.isfinite(pr)
    gt, pr = gt[valid], pr[valid]
    ss_res = np.sum((gt-pr)**2); ss_tot = np.sum((gt-gt.mean())**2)
    return {
        "MAE": float(np.abs(pr-gt).mean()),
        "median_rel_err": float(np.median(np.abs(pr-gt)/(gt+1e-9))),
        "R2": float(1 - ss_res/ss_tot) if ss_tot > 0 else float("nan"),
        "ratio": float(np.mean(pr/(gt+1e-9))),
    }

print("\n" + "="*70)
print(f"Path A INC: {metrics(df_a, 'inc')}")
print(f"Path B INC: {metrics(df_b, 'inc')}")
print(f"Path A BG : {metrics(df_a, 'bg')}")
print(f"Path B BG : {metrics(df_b, 'bg')}")
print("="*70)

# Plot
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
materials = sorted(df_a["inc_material"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(materials)))

for col, (df, title) in enumerate([(df_a, "Path A: raw"), (df_b, "Path B: rescaled")]):
    ax = axes[0, col]
    for mat, c in zip(materials, colors):
        sub = df[df["inc_material"] == mat]
        ax.scatter(sub["gt_inc"], sub["pred_inc"], s=30, alpha=0.6, label=mat, color=c)
    m_max = max(df["gt_inc"].max(), df["pred_inc"].max(), 1.8) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "inc")
    ax.set_title(f"{title} — Inclusion\nR²={M['R2']:.2f}, ratio={M['ratio']:.2f}")
    if col == 0: ax.legend(fontsize=8)
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

    ax = axes[1, col]
    ax.scatter(df["gt_bg"], df["pred_bg"], s=30, alpha=0.6, c="steelblue")
    m_max = max(df["gt_bg"].max(), df["pred_bg"].max(), 0.5) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "bg")
    ax.set_title(f"{title} — Background\nR²={M['R2']:.2f}, ratio={M['ratio']:.2f}")
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

plt.suptitle("Path A vs Path B: does input rescaling fix zero-shot?", fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(ROOT / "path_a_vs_b.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved path_a_vs_b.png")
