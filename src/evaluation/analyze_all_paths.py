# analyze_all_paths.py
# Side-by-side comparison of zero-shot (A), rescaled-input (B), and trained-from-scratch (C).

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")

def load_and_collapse(path):
    P = np.load(path, allow_pickle=True)
    pred = np.asarray(P["pred_muas"])
    gt   = np.asarray(P["gt_muas"])
    seg  = np.asarray(P["segmentations"])
    meta = P["metadata"]
    rows = []
    for i in range(len(meta)):
        bm = (seg[i] == 1); im = (seg[i] == 2)
        if not (bm.any() and im.any()): continue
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
    return df.groupby(["phantom_id","wavelength","inc_material"], as_index=False).agg(
        gt_inc=("gt_inc","mean"), gt_bg=("gt_bg","mean"),
        pred_inc=("pred_inc","mean"), pred_bg=("pred_bg","mean"))

print("Loading Path A...")
df_a = load_and_collapse(ROOT / "predictions.npz")
print("Loading Path B...")
df_b = load_and_collapse(ROOT / "predictions_path_b.npz")
print("Loading Path C...")
df_c = load_and_collapse(ROOT / "predictions_path_c.npz")

def metrics(df, region):
    gt = df[f"gt_{region}"].values; pr = df[f"pred_{region}"].values
    valid = np.isfinite(gt) & np.isfinite(pr)
    gt, pr = gt[valid], pr[valid]
    ss_res = np.sum((gt-pr)**2); ss_tot = np.sum((gt-gt.mean())**2)
    return {
        "n": len(gt),
        "MAE": float(np.abs(pr-gt).mean()),
        "median_rel_err_pct": float(np.median(np.abs(pr-gt)/(gt+1e-9))*100),
        "R2": float(1 - ss_res/ss_tot) if ss_tot > 0 else float("nan"),
        "pearson_r": float(np.corrcoef(gt, pr)[0,1]),
        "ratio": float(np.mean(pr/(gt+1e-9))),
    }

print("\n" + "="*72)
print(f"{'':30s} {'INCLUSION':>20s} {'BACKGROUND':>20s}")
for label, df in [("Path A (zero-shot)", df_a),
                  ("Path B (rescaled)",  df_b),
                  ("Path C (trained)",   df_c)]:
    inc = metrics(df, "inc"); bg = metrics(df, "bg")
    print(f"{label:30s} R²={inc['R2']:+.2f} ratio={inc['ratio']:.2f}  R²={bg['R2']:+.2f} ratio={bg['ratio']:.2f}")
print("="*72)

# 3x2 scatter plot
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
mats = sorted(df_a["inc_material"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(mats)))

for col, (df, title) in enumerate([(df_a, "Path A: zero-shot"),
                                    (df_b, "Path B: rescaled inputs"),
                                    (df_c, "Path C: trained from scratch")]):
    # Inclusion
    ax = axes[0, col]
    for mat, c in zip(mats, colors):
        sub = df[df["inc_material"] == mat]
        ax.scatter(sub["gt_inc"], sub["pred_inc"], s=30, alpha=0.6, label=mat, color=c)
    m_max = max(df["gt_inc"].max(), df["pred_inc"].max(), 1.8) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "inc")
    ax.set_title(f"{title} — Inclusion\nR²={M['R2']:.2f}, ratio={M['ratio']:.2f}, "
                 f"med rel err={M['median_rel_err_pct']:.0f}%")
    if col == 0: ax.legend(fontsize=8)
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

    # Background
    ax = axes[1, col]
    ax.scatter(df["gt_bg"], df["pred_bg"], s=30, alpha=0.6, c="steelblue")
    m_max = max(df["gt_bg"].max(), df["pred_bg"].max(), 0.5) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT µₐ (cm⁻¹)"); ax.set_ylabel("Predicted µₐ (cm⁻¹)")
    M = metrics(df, "bg")
    ax.set_title(f"{title} — Background\nR²={M['R2']:.2f}, ratio={M['ratio']:.2f}")
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

plt.suptitle("Comparison: Path A → Path B → Path C\n"
             "Inclusion (top) and Background (bottom) µₐ recovery",
             fontsize=14, y=1.00)
plt.tight_layout()
plt.savefig(ROOT / "all_paths_comparison.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"\nSaved all_paths_comparison.png")

# Per-phantom prediction images for Path C
P = np.load(ROOT / "predictions_path_c.npz", allow_pickle=True)
raw_inputs = P["raw_inputs"]; pred_muas = P["pred_muas"]; gt_muas = P["gt_muas"]
segs = P["segmentations"]; meta = P["metadata"]

fig, axes = plt.subplots(3, 10, figsize=(22, 8))
for pid in range(1, 11):
    found = None
    for i, m in enumerate(meta):
        if m["phantom_id"] == pid and m["wavelength_nm"] == 800.0:
            found = i; break
    if found is None: continue

    inp = raw_inputs[found]; gt = gt_muas[found]; pred = pred_muas[found]; seg = segs[found]
    inc_gt = float(gt[seg==2].mean()); inc_pred = float(np.median(pred[seg==2]))

    axes[0, pid-1].imshow(inp, cmap="gray"); axes[0, pid-1].axis("off")
    axes[0, pid-1].set_title(f"P{pid:02d} {m['inc_material']}", fontsize=9)
    axes[1, pid-1].imshow(gt, cmap="hot", vmin=0, vmax=2); axes[1, pid-1].axis("off")
    axes[1, pid-1].set_title(f"GT inc={inc_gt:.2f}", fontsize=9)
    axes[2, pid-1].imshow(pred, cmap="hot", vmin=0, vmax=2); axes[2, pid-1].axis("off")
    axes[2, pid-1].set_title(f"Pred inc={inc_pred:.2f}", fontsize=9)

axes[0,0].set_ylabel("Input"); axes[1,0].set_ylabel("GT µₐ"); axes[2,0].set_ylabel("Pred µₐ")
plt.suptitle("Path C: trained-from-scratch predictions @ 800 nm (held-out validation)", fontsize=13)
plt.tight_layout()
plt.savefig(ROOT / "path_c_per_phantom.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved path_c_per_phantom.png")

# Save summary
collapsed_c = df_c.copy()
collapsed_c.to_csv(ROOT / "path_c_summary.csv", index=False)
print(f"Saved path_c_summary.csv")