# analyze_path_b.py
# Same analysis as Path A but on the rescaled-input predictions.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
P_A = np.load(ROOT / "predictions.npz", allow_pickle=True)
P_B = np.load(ROOT / "predictions_path_b.npz", allow_pickle=True)

def collapse(P):
    rows = []
    for i, m in enumerate(P["metadata"]):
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
    return df.groupby(
        ["phantom_id", "wavelength", "inc_material"], as_index=False
    ).agg(gt_inc=("gt_inc","mean"), gt_bg=("gt_bg","mean"),
          pred_inc=("pred_inc","mean"), pred_bg=("pred_bg","mean"))

df_a = collapse(P_A); df_a["path"] = "A (raw)"
df_b = collapse(P_B); df_b["path"] = "B (rescaled)"

def metrics(df, region):
    gt, pr = df[f"gt_{region}"].values, df[f"pred_{region}"].values
    valid = np.isfinite(gt) & np.isfinite(pr)
    gt, pr = gt[valid], pr[valid]
    ss_res = np.sum((gt - pr)**2); ss_tot = np.sum((gt - gt.mean())**2)
    return {
        "MAE": float(np.abs(pr-gt).mean()),
        "median_rel_err": float(np.median(np.abs(pr-gt)/(gt+1e-9))),
        "R2": 1 - ss_res/ss_tot if ss_tot > 0 else np.nan,
        "pearson_r": float(np.corrcoef(gt, pr)[0,1]),
        "pred_to_gt_ratio": float(np.mean(pr/(gt+1e-9))),
    }

print("=" * 70)
print("Path A (raw inputs) — INCLUSION:    ", metrics(df_a, "inc"))
print("Path B (rescaled inputs) — INCLUSION:", metrics(df_b, "inc"))
print("Path A (raw inputs) — BACKGROUND:    ", metrics(df_a, "bg"))
print("Path B (rescaled inputs) — BACKGROUND:", metrics(df_b, "bg"))
print("=" * 70)

# Side-by-side scatter
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
materials = sorted(df_a["inc_material"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(materials)))

for col, (df, title) in enumerate([(df_a, "Path A: raw inputs"),
                                    (df_b, "Path B: rescaled inputs")]):
    # Inclusion
    ax = axes[0, col]
    for mat, c in zip(materials, colors):
        sub = df[df["inc_material"] == mat]
        ax.scatter(sub["gt_inc"], sub["pred_inc"], s=30, alpha=0.6, label=mat, color=c)
    m_max = max(df["gt_inc"].max(), df["pred_inc"].max(), 1.8) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "inc")
    ax.set_title(f"{title} — Inclusion\nR²={M['R2']:.2f}, ratio={M['pred_to_gt_ratio']:.2f}")
    if col == 0: ax.legend(fontsize=8)
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

    # Background
    ax = axes[1, col]
    ax.scatter(df["gt_bg"], df["pred_bg"], s=30, alpha=0.6, c="steelblue")
    m_max = max(df["gt_bg"].max(), df["pred_bg"].max(), 0.5) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "bg")
    ax.set_title(f"{title} — Background\nR²={M['R2']:.2f}, ratio={M['pred_to_gt_ratio']:.2f}")
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

plt.suptitle("Path A vs Path B: does rescaling inputs to paper's distribution help?",
             fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig(ROOT / "path_a_vs_b.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"\nSaved path_a_vs_b.png")