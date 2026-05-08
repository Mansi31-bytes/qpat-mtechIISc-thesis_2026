# inspect_dataset.py
# Visualize one sample per phantom: reconstruction + segmentation overlay + mua map.

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
DATASET_DIR = ROOT / "dataset"

fig, axes = plt.subplots(3, 10, figsize=(28, 9))

for pid in range(1, 11):
    f = DATASET_DIR / f"P{pid:02d}_z0_wl800.npz"
    if not f.exists():
        for r in range(3):
            axes[r, pid-1].set_title(f"P{pid:02d} MISSING")
        continue
    d = np.load(f, allow_pickle=True)

    # Row 1: reconstruction with segmentation contour overlay
    ax = axes[0, pid-1]
    ax.imshow(d["features_das"], cmap="gray")
    ax.contour(d["segmentation"] == 1, levels=[0.5], colors="cyan", linewidths=1)
    ax.contour(d["segmentation"] == 2, levels=[0.5], colors="lime", linewidths=1.5)
    ax.set_title(f"P{pid:02d}: {d['inc_material']} {d['inc_depth']}")
    ax.set_xticks([]); ax.set_yticks([])

    # Row 2: segmentation alone
    ax = axes[1, pid-1]
    ax.imshow(d["segmentation"], cmap="viridis", vmin=0, vmax=2)
    ax.set_title("Seg")
    ax.set_xticks([]); ax.set_yticks([])

    # Row 3: GT mua map
    ax = axes[2, pid-1]
    im = ax.imshow(d["mua"], cmap="hot", vmin=0, vmax=2)
    bg_mua = float(d["mua"][d["segmentation"]==1][0])
    inc_mua = float(d["mua"][d["segmentation"]==2][0]) if (d["segmentation"]==2).any() else 0
    ax.set_title(f"µₐ\nbg={bg_mua:.2f} inc={inc_mua:.2f}")
    ax.set_xticks([]); ax.set_yticks([])

axes[0,0].set_ylabel("Recon + seg overlay", fontsize=11)
axes[1,0].set_ylabel("Segmentation", fontsize=11)
axes[2,0].set_ylabel("GT µₐ [cm⁻¹]", fontsize=11)

plt.suptitle("Dataset sanity check: all 10 phantoms @ z=0, 800 nm", fontsize=14)
plt.tight_layout()
plt.savefig("dataset_check.png", dpi=100, bbox_inches="tight")
plt.show()