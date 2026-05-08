# look_at_paper_predictions.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

W = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\model_weights_experiment")
d = np.load(W / "fold_1" / "data.npz")

# Pick an arbitrary sample (e.g., index 100)
i = 100
inp = d["gt_inputs"][i, 0, 0]      # the normalized input
gt_mua = d["gt_muas"][i, 0, 0]
est_mua = d["est_muas"][i, 0, 0]
seg = d["gt_segmentations"][i, 0, 0]

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
axes[0].imshow(inp, cmap="gray"); axes[0].set_title("Input (normalized)")
plt.colorbar(axes[0].images[0], ax=axes[0], fraction=0.046)
axes[1].imshow(seg, cmap="viridis"); axes[1].set_title("Segmentation")
plt.colorbar(axes[1].images[0], ax=axes[1], fraction=0.046)
axes[2].imshow(gt_mua, cmap="hot", vmin=0, vmax=3); axes[2].set_title("GT µa")
plt.colorbar(axes[2].images[0], ax=axes[2], fraction=0.046)
axes[3].imshow(est_mua, cmap="hot", vmin=0, vmax=3); axes[3].set_title("Predicted µa")
plt.colorbar(axes[3].images[0], ax=axes[3], fraction=0.046)
plt.suptitle(f"Paper's fold_1, sample {i} — what the pre-trained network does on their data")
plt.tight_layout()
plt.savefig("paper_example.png", dpi=100)
plt.show()