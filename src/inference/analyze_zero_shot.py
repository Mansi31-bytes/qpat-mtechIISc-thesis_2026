# analyze_zero_shot.py
# Path A.1: collapse 1218 predictions to 210 per-(phantom, wavelength) data points,
# compute metrics, generate figures.

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
P = np.load(ROOT / "predictions.npz", allow_pickle=True)

raw_inputs = P["raw_inputs"]      # (1218, 288, 288)
pred_muas  = P["pred_muas"]
gt_muas    = P["gt_muas"]
segs       = P["segmentations"]
meta       = P["metadata"]

print(f"Total samples: {len(meta)}")

# ---- Build per-sample summary ----
rows = []
for i, m in enumerate(meta):
    seg = segs[i]
    pred = pred_muas[i]
    gt = gt_muas[i]
    bg_mask = (seg == 1)
    inc_mask = (seg == 2)
    rows.append({
        "phantom_id": int(m["phantom_id"]),
        "z_idx":      int(m["z_idx"]),
        "wavelength": float(m["wavelength_nm"]),
        "inc_material": str(m["inc_material"]),
        "inc_depth":   str(m["inc_depth"]),
        "gt_inc":      float(gt[inc_mask].mean())  if inc_mask.any() else np.nan,
        "gt_bg":       float(gt[bg_mask].mean())   if bg_mask.any() else np.nan,
        "pred_inc":    float(np.median(pred[inc_mask])) if inc_mask.any() else np.nan,
        "pred_bg":     float(np.median(pred[bg_mask]))  if bg_mask.any() else np.nan,
    })

df = pd.DataFrame(rows)
print(f"Per-sample data: {len(df)} rows")

# ---- Average across z within each (phantom, wavelength) pair ----
collapsed = df.groupby(
    ["phantom_id", "wavelength", "inc_material", "inc_depth"], as_index=False
).agg(
    gt_inc=("gt_inc", "mean"),
    gt_bg=("gt_bg", "mean"),
    pred_inc=("pred_inc", "mean"),
    pred_bg=("pred_bg", "mean"),
)
print(f"After z-collapse: {len(collapsed)} rows (expected ~210)")

# Save the table for thesis-ready reference
csv_out = ROOT / "zero_shot_summary.csv"
collapsed.to_csv(csv_out, index=False)
print(f"Saved per-sample summary: {csv_out}")

# ---- Aggregate metrics ----
def metrics(gt, pred):
    gt = np.asarray(gt); pred = np.asarray(pred)
    valid = np.isfinite(gt) & np.isfinite(pred)
    gt, pred = gt[valid], pred[valid]
    if len(gt) < 2:
        return {}
    abs_err = np.abs(pred - gt)
    rel_err = abs_err / (gt + 1e-9)
    ss_res = np.sum((gt - pred)**2)
    ss_tot = np.sum((gt - gt.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "n": len(gt),
        "MAE": float(abs_err.mean()),
        "median_AE": float(np.median(abs_err)),
        "median_relative_err": float(np.median(rel_err)),
        "R2": float(r2),
        "pearson_r": float(np.corrcoef(gt, pred)[0, 1]) if len(gt) > 1 else np.nan,
        "mean_pred_to_gt_ratio": float(np.mean(pred / (gt + 1e-9))),
    }

inc_metrics = metrics(collapsed["gt_inc"], collapsed["pred_inc"])
bg_metrics  = metrics(collapsed["gt_bg"],  collapsed["pred_bg"])

print("\n=== Inclusion region metrics ===")
for k, v in inc_metrics.items(): print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
print("\n=== Background region metrics ===")
for k, v in bg_metrics.items(): print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

# ---- Figure 1: Headline scatter plots (inclusion + background) ----
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))

ax = axes[0]
materials = collapsed["inc_material"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(materials)))
for mat, col in zip(materials, colors):
    sub = collapsed[collapsed["inc_material"] == mat]
    ax.scatter(sub["gt_inc"], sub["pred_inc"], s=30, alpha=0.6, label=mat, color=col)
m = max(collapsed["gt_inc"].max(), collapsed["pred_inc"].max()) * 1.1
ax.plot([0, m], [0, m], "k--", linewidth=1, label="y = x (perfect)")
ax.plot([0, m], [0, m/2], "r:", linewidth=1, label="y = x/2 (2× underpred)")
ax.set_xlabel("GT µₐ (cm⁻¹) — DIS measured", fontsize=11)
ax.set_ylabel("Predicted µₐ (cm⁻¹) — network output", fontsize=11)
ax.set_title(f"Inclusion region\nR² = {inc_metrics['R2']:.3f}, "
             f"median rel err = {inc_metrics['median_relative_err']*100:.1f}%")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)
ax.set_xlim(0, m); ax.set_ylim(0, m)

ax = axes[1]
ax.scatter(collapsed["gt_bg"], collapsed["pred_bg"], s=30, alpha=0.6, c="steelblue")
m_bg = max(collapsed["gt_bg"].max(), collapsed["pred_bg"].max()) * 1.1
ax.plot([0, m_bg], [0, m_bg], "k--", linewidth=1)
ax.set_xlabel("GT µₐ (cm⁻¹) — DIS measured", fontsize=11)
ax.set_ylabel("Predicted µₐ (cm⁻¹) — network output", fontsize=11)
ax.set_title(f"Background region\nR² = {bg_metrics['R2']:.3f}, "
             f"median rel err = {bg_metrics['median_relative_err']*100:.1f}%")
ax.grid(alpha=0.3)
ax.set_xlim(0, m_bg); ax.set_ylim(0, m_bg)

plt.suptitle("Zero-shot: paper's pre-trained network on your phantoms\n"
             "(z-averaged within each phantom × wavelength)", fontsize=13)
plt.tight_layout()
plt.savefig(ROOT / "zero_shot_scatter.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"\nSaved zero_shot_scatter.png")

# ---- Figure 2: Per-wavelength accuracy ----
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
for mat, col in zip(materials, colors):
    sub = collapsed[collapsed["inc_material"] == mat].sort_values("wavelength")
    sub_grp = sub.groupby("wavelength")[["gt_inc", "pred_inc"]].mean().reset_index()
    ax.plot(sub_grp["wavelength"], sub_grp["gt_inc"], "o-", color=col, alpha=0.4,
            label=f"{mat} GT", markersize=5)
    ax.plot(sub_grp["wavelength"], sub_grp["pred_inc"], "s--", color=col, alpha=0.9,
            label=f"{mat} Pred", markersize=5)
ax.set_xlabel("Wavelength (nm)", fontsize=11)
ax.set_ylabel("Inclusion µₐ (cm⁻¹)", fontsize=11)
ax.set_title("Per-wavelength inclusion µₐ: GT (DIS) vs prediction\n"
             "Solid = ground truth, dashed = prediction", fontsize=12)
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(ROOT / "zero_shot_per_wavelength.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved zero_shot_per_wavelength.png")

# ---- Figure 3: Per-phantom prediction images (z=0, 800nm) ----
import matplotlib.gridspec as gridspec
fig = plt.figure(figsize=(22, 8))
gs = gridspec.GridSpec(3, 10, figure=fig, hspace=0.3, wspace=0.1)

for pid in range(1, 11):
    found = None
    for i, m in enumerate(meta):
        if m["phantom_id"] == pid and m["z_idx"] == 0 and m["wavelength_nm"] == 800.0:
            found = i; break
    if found is None: continue
    inp = raw_inputs[found]; gt = gt_muas[found]; pred = pred_muas[found]; seg = segs[found]
    inc_gt = float(gt[seg==2].mean()); inc_pred = float(np.median(pred[seg==2]))

    ax = fig.add_subplot(gs[0, pid-1])
    ax.imshow(inp, cmap="gray"); ax.axis("off")
    ax.set_title(f"P{pid:02d} {m['inc_material']}\ninput", fontsize=9)

    ax = fig.add_subplot(gs[1, pid-1])
    ax.imshow(gt, cmap="hot", vmin=0, vmax=2); ax.axis("off")
    ax.set_title(f"GT µₐ\ninc={inc_gt:.2f}", fontsize=9)

    ax = fig.add_subplot(gs[2, pid-1])
    ax.imshow(pred, cmap="hot", vmin=0, vmax=2); ax.axis("off")
    ax.set_title(f"Predicted\ninc={inc_pred:.2f}", fontsize=9)

plt.suptitle("Predictions @ z=0, 800 nm — same colorbar (vmin=0, vmax=2 cm⁻¹)", fontsize=13)
plt.savefig(ROOT / "zero_shot_per_phantom.png", dpi=120, bbox_inches="tight")
plt.close()
print(f"Saved zero_shot_per_phantom.png")

# ---- Save metrics to JSON for the writeup ----
import json
all_metrics = {"inclusion": inc_metrics, "background": bg_metrics}
(ROOT / "zero_shot_metrics.json").write_text(json.dumps(all_metrics, indent=2))
print(f"\nSaved zero_shot_metrics.json")

print("\n=== Path A.1 done ===")
print("Files written:")
print("  zero_shot_summary.csv     (per-(phantom, wavelength) table)")
print("  zero_shot_metrics.json    (aggregate metrics)")
print("  zero_shot_scatter.png     (headline figure)")
print("  zero_shot_per_wavelength.png")
print("  zero_shot_per_phantom.png")