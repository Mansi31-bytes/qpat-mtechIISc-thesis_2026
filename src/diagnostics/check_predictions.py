# check_predictions.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
P = np.load(ROOT / "predictions.npz", allow_pickle=True)

raw_inputs = P["raw_inputs"]
pred_muas = P["pred_muas"]
gt_muas = P["gt_muas"]
segs = P["segmentations"]
meta = P["metadata"]

print(f"Total samples: {len(meta)}")

# Show predictions for one sample per phantom at z=0, 800nm
fig, axes = plt.subplots(4, 10, figsize=(28, 11))

for pid in range(1, 11):
    # Find the (phantom_id=pid, z=0, wl=800) sample
    for i, m in enumerate(meta):
        if m["phantom_id"] == pid and m["z_idx"] == 0 and m["wavelength_nm"] == 800.0:
            break
    else:
        continue

    inp = raw_inputs[i]
    gt = gt_muas[i]
    pred = pred_muas[i]
    seg = segs[i]

    inc_gt = float(gt[seg == 2].mean()) if (seg == 2).any() else 0
    inc_pred = float(pred[seg == 2].mean()) if (seg == 2).any() else 0
    bg_gt = float(gt[seg == 1].mean()) if (seg == 1).any() else 0
    bg_pred = float(pred[seg == 1].mean()) if (seg == 1).any() else 0

    # Row 0: input
    axes[0, pid-1].imshow(inp, cmap="gray")
    axes[0, pid-1].set_title(f"P{pid:02d} {m['inc_material']}", fontsize=10)
    axes[0, pid-1].axis("off")

    # Row 1: GT µₐ
    axes[1, pid-1].imshow(gt, cmap="hot", vmin=0, vmax=2)
    axes[1, pid-1].set_title(f"GT inc={inc_gt:.2f} bg={bg_gt:.2f}", fontsize=9)
    axes[1, pid-1].axis("off")

    # Row 2: Predicted µₐ
    axes[2, pid-1].imshow(pred, cmap="hot", vmin=0, vmax=2)
    axes[2, pid-1].set_title(f"Pred inc={inc_pred:.2f} bg={bg_pred:.2f}", fontsize=9)
    axes[2, pid-1].axis("off")

    # Row 3: Difference
    diff = pred - gt
    axes[3, pid-1].imshow(diff, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[3, pid-1].set_title(f"Pred - GT", fontsize=9)
    axes[3, pid-1].axis("off")

axes[0,0].set_ylabel("Input", fontsize=12)
axes[1,0].set_ylabel("GT µₐ", fontsize=12)
axes[2,0].set_ylabel("Predicted µₐ", fontsize=12)
axes[3,0].set_ylabel("Pred − GT", fontsize=12)

plt.suptitle("Zero-shot inference results @ z=0, 800 nm — values are mean within region",
             fontsize=14)
plt.tight_layout()
plt.savefig("predictions_at_800nm.png", dpi=100, bbox_inches="tight")
plt.show()
print("Saved predictions_at_800nm.png")