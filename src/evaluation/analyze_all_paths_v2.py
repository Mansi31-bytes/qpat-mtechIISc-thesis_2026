# analyze_all_paths_v2.py
# Compare all 4 configurations:
#   Path A: zero-shot (paper's pretrained, raw inputs)
#   Path B: rescaled inputs
#   Path C v1: locally trained on 10 phantoms (old)
#   Path C v2: locally trained on 19 phantoms (new)
# Also produces the P20 sanity-check figure.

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
        if not bm.any():  # P20 has no inclusion - we'll skip from this scatter
            continue
        if not im.any():  # also skip if somehow no inclusion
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
    return df.groupby(["phantom_id","wavelength","inc_material"], as_index=False).agg(
        gt_inc=("gt_inc","mean"), gt_bg=("gt_bg","mean"),
        pred_inc=("pred_inc","mean"), pred_bg=("pred_bg","mean"))

print("Loading...")
df_a = load_and_collapse(ROOT / "predictions.npz")               # Path A: zero-shot
df_b = load_and_collapse(ROOT / "predictions_path_b.npz")        # Path B: rescaled
df_c1 = load_and_collapse(ROOT / "predictions_path_c.npz")       # Path C v1
df_c2 = load_and_collapse(ROOT / "predictions_path_c_v2.npz")    # Path C v2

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

print("\n" + "="*84)
print(f"{'Path':35s} {'INCLUSION':>22s} {'BACKGROUND':>22s}")
print("="*84)
for label, df in [("Path A (zero-shot)", df_a),
                  ("Path B (rescaled)",  df_b),
                  ("Path C v1 (10 phantoms)", df_c1),
                  ("Path C v2 (19 phantoms)", df_c2)]:
    inc = metrics(df, "inc"); bg = metrics(df, "bg")
    print(f"{label:35s} R2={inc['R2']:+.2f} ratio={inc['ratio']:.2f}  "
          f"R2={bg['R2']:+.2f} ratio={bg['ratio']:.2f}")
print("="*84)

# 4-column scatter plot
fig, axes = plt.subplots(2, 4, figsize=(24, 12))
all_mats = sorted(set(df_a["inc_material"]) | set(df_c2["inc_material"]))
colors = plt.cm.tab10(np.linspace(0, 1, len(all_mats)))
mat_color_map = dict(zip(all_mats, colors))

for col, (df, title) in enumerate([
    (df_a, "Path A: zero-shot"),
    (df_b, "Path B: rescaled inputs"),
    (df_c1, "Path C v1: trained on 10 phantoms"),
    (df_c2, "Path C v2: trained on 19 phantoms"),
]):
    # Inclusion
    ax = axes[0, col]
    for mat in sorted(df["inc_material"].unique()):
        sub = df[df["inc_material"] == mat]
        c = mat_color_map.get(mat, "gray")
        ax.scatter(sub["gt_inc"], sub["pred_inc"], s=25, alpha=0.6, label=mat, color=c)
    m_max = max(df["gt_inc"].max(), df["pred_inc"].max(), 1.8) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT mua (cm-1)"); ax.set_ylabel("Predicted mua (cm-1)")
    M = metrics(df, "inc")
    ax.set_title(f"{title}\nInclusion: R2={M['R2']:.2f}, ratio={M['ratio']:.2f}, "
                 f"medRE={M['median_rel_err_pct']:.0f}%", fontsize=10)
    if col == 0:
        ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

    # Background
    ax = axes[1, col]
    ax.scatter(df["gt_bg"], df["pred_bg"], s=25, alpha=0.6, c="steelblue")
    m_max = max(df["gt_bg"].max(), df["pred_bg"].max(), 0.5) * 1.05
    ax.plot([0, m_max], [0, m_max], "k--", linewidth=1)
    ax.set_xlabel("GT mua (cm-1)"); ax.set_ylabel("Predicted mua (cm-1)")
    M = metrics(df, "bg")
    ax.set_title(f"{title}\nBackground: R2={M['R2']:.2f}, ratio={M['ratio']:.2f}",
                 fontsize=10)
    ax.grid(alpha=0.3); ax.set_xlim(0, m_max); ax.set_ylim(0, m_max)

plt.suptitle("Comparison: Path A -> B -> C v1 -> C v2 (Inclusion top, Background bottom)",
             fontsize=14, y=1.00)
plt.tight_layout()
plt.savefig(ROOT / "all_paths_comparison_v2.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved all_paths_comparison_v2.png")

# Per-phantom prediction images for Path C v2
P = np.load(ROOT / "predictions_path_c_v2.npz", allow_pickle=True)
raw_inputs = P["raw_inputs"]; pred_muas = P["pred_muas"]; gt_muas = P["gt_muas"]
segs = P["segmentations"]; meta = P["metadata"]

fig, axes = plt.subplots(3, 19, figsize=(38, 7))
phantom_ids = [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]
for i, pid in enumerate(phantom_ids):
    found = None
    for j, m in enumerate(meta):
        if m["phantom_id"] == pid and m["wavelength_nm"] == 800.0:
            found = j; break
    if found is None: continue

    inp = raw_inputs[found]; gt = gt_muas[found]; pred = pred_muas[found]; seg = segs[found]
    inc_gt = float(gt[seg==2].mean()) if (seg==2).any() else 0
    inc_pred = float(np.median(pred[seg==2])) if (seg==2).any() else 0

    axes[0, i].imshow(inp, cmap="gray"); axes[0, i].axis("off")
    axes[0, i].set_title(f"P{pid:02d}\n{m['inc_material']}", fontsize=8)
    axes[1, i].imshow(gt, cmap="hot", vmin=0, vmax=2); axes[1, i].axis("off")
    axes[1, i].set_title(f"GT {inc_gt:.2f}", fontsize=8)
    axes[2, i].imshow(pred, cmap="hot", vmin=0, vmax=2); axes[2, i].axis("off")
    axes[2, i].set_title(f"Pred {inc_pred:.2f}", fontsize=8)

plt.suptitle("Path C v2: trained-from-scratch predictions @ 800 nm (held-out validation, 19 phantoms)",
             fontsize=12)
plt.tight_layout()
plt.savefig(ROOT / "path_c_v2_per_phantom.png", dpi=100, bbox_inches="tight")
plt.close()
print("Saved path_c_v2_per_phantom.png")

# P20 sanity-check figure
P20 = np.load(ROOT / "predictions_p20_sanity.npz", allow_pickle=True)
p20_inputs = P20["raw_inputs"]; p20_pred = P20["pred_muas"]; p20_gt = P20["gt_muas"]
p20_seg = P20["segmentations"]; p20_meta = P20["metadata"]

# Pick 7 evenly-spaced wavelengths to show
wls_to_show = [700, 730, 760, 790, 820, 850, 880]
indices = []
for w in wls_to_show:
    for j, m in enumerate(p20_meta):
        if abs(m["wavelength_nm"] - w) < 5:
            indices.append(j); break

fig, axes = plt.subplots(3, len(indices), figsize=(3*len(indices), 9))
for col, idx in enumerate(indices):
    inp = p20_inputs[idx]; gt = p20_gt[idx]; pred = p20_pred[idx]; seg = p20_seg[idx]
    bg_mask = (seg == 1)
    bg_pred_mean = float(pred[bg_mask].mean()) if bg_mask.any() else 0
    bg_gt_mean = float(gt[bg_mask].mean()) if bg_mask.any() else 0

    axes[0, col].imshow(inp, cmap="gray")
    axes[0, col].axis("off")
    axes[0, col].set_title(f"{p20_meta[idx]['wavelength_nm']:.0f} nm\ninput", fontsize=9)
    axes[1, col].imshow(gt, cmap="hot", vmin=0, vmax=0.5); axes[1, col].axis("off")
    axes[1, col].set_title(f"GT mua\n(uniform={bg_gt_mean:.3f})", fontsize=9)
    axes[2, col].imshow(pred, cmap="hot", vmin=0, vmax=0.5); axes[2, col].axis("off")
    axes[2, col].set_title(f"Predicted\n(mean={bg_pred_mean:.3f})", fontsize=9)

plt.suptitle("P20 sanity check: pure-background phantom (no inclusion). "
             "Network should predict uniform mua matching GT background.",
             fontsize=12)
plt.tight_layout()
plt.savefig(ROOT / "p20_sanity_check.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved p20_sanity_check.png")

# Save summary CSV
df_c2.to_csv(ROOT / "path_c_v2_summary.csv", index=False)
print("Saved path_c_v2_summary.csv")

print("\nAll analyses complete.")