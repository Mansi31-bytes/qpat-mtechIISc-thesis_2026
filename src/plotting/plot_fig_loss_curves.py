# plot_fig_loss_curves.py
# Training and validation loss curves across 5 cross-validation folds.
#
# Looks for per-epoch loss data in several plausible locations:
#   1. path_c_weights_v2/fold_N/loss_history.json
#   2. path_c_weights_v2/fold_N/training_log.json
#   3. path_c_weights_v2/fold_N/losses.npy
#   4. path_c_weights_v2/fold_N/training_log.txt or .csv
#
# If none exist, the script tells you clearly what to do.
#
# Run from project root:  python plot_fig_loss_curves.py
# Output: fig_loss_curves_5_folds.png  (if losses found)

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
WEIGHTS_DIR = ROOT / "path_c_weights_v2"
OUT_PATH = ROOT / "fig_loss_curves_5_folds.png"

# Best validation losses (from training summary, hard-coded as fallback labels)
KNOWN_BEST_VAL = {0: 0.050, 1: 0.173, 2: 0.133, 3: 0.152, 4: 0.265}


def try_load_fold_losses(fold_dir):
    """
    Try multiple file naming conventions to find per-epoch losses.
    Returns dict {"train": np.array, "val": np.array, "epochs": np.array} or None.
    """
    # Convention 1: loss_history.json with keys train_loss, val_loss
    f = fold_dir / "loss_history.json"
    if f.exists():
        d = json.loads(f.read_text())
        return {
            "train":  np.array(d.get("train_loss", d.get("train", []))),
            "val":    np.array(d.get("val_loss",   d.get("val",   []))),
            "epochs": np.arange(1, len(d.get("train_loss", d.get("train", []))) + 1),
            "source": "loss_history.json"
        }

    # Convention 2: training_log.json with list of epoch records
    f = fold_dir / "training_log.json"
    if f.exists():
        d = json.loads(f.read_text())
        if isinstance(d, list) and len(d) and "train_loss" in d[0]:
            return {
                "train":  np.array([rec["train_loss"] for rec in d]),
                "val":    np.array([rec.get("val_loss", np.nan) for rec in d]),
                "epochs": np.array([rec.get("epoch", i+1) for i, rec in enumerate(d)]),
                "source": "training_log.json"
            }

    # Convention 3: losses.npy
    f = fold_dir / "losses.npy"
    if f.exists():
        arr = np.load(f, allow_pickle=True)
        if arr.dtype == object and len(arr.shape) == 0:
            # Saved as a dict
            d = arr.item()
            return {
                "train":  np.array(d.get("train", d.get("train_loss", []))),
                "val":    np.array(d.get("val", d.get("val_loss", []))),
                "epochs": np.arange(1, len(d.get("train", [])) + 1),
                "source": "losses.npy"
            }
        elif arr.shape == (2, ) or len(arr.shape) == 2:
            # Try as 2-row array: [train, val]
            return {
                "train":  np.array(arr[0]),
                "val":    np.array(arr[1]),
                "epochs": np.arange(1, len(arr[0]) + 1),
                "source": "losses.npy"
            }

    # Convention 4: CSV training_log.csv
    f = fold_dir / "training_log.csv"
    if f.exists():
        try:
            import pandas as pd
            df = pd.read_csv(f)
            cols = {c.lower(): c for c in df.columns}
            train_col = cols.get("train_loss") or cols.get("train")
            val_col = cols.get("val_loss") or cols.get("val")
            if train_col and val_col:
                return {
                    "train":  df[train_col].values,
                    "val":    df[val_col].values,
                    "epochs": df.get("epoch", np.arange(1, len(df) + 1)),
                    "source": "training_log.csv"
                }
        except Exception as e:
            print(f"  Could not parse {f}: {e}")

    return None


# --- Search all 5 folds ---
fold_data = {}
for fold in range(5):
    fold_dir = WEIGHTS_DIR / f"fold_{fold}"
    if not fold_dir.exists():
        print(f"WARNING: {fold_dir} not found, skipping fold {fold}")
        continue
    losses = try_load_fold_losses(fold_dir)
    if losses is not None:
        fold_data[fold] = losses
        print(f"Fold {fold}: loaded losses from {losses['source']} "
              f"({len(losses['train'])} epochs)")
    else:
        print(f"Fold {fold}: no per-epoch loss file found in {fold_dir}")
        print(f"  Files present: {sorted(p.name for p in fold_dir.iterdir() if p.is_file())}")

# --- If no fold has losses, print guidance and exit ---
if not fold_data:
    print()
    print("=" * 70)
    print("NO PER-EPOCH LOSS DATA FOUND.")
    print("=" * 70)
    print()
    print("Your training script (train_path_c.py) did not save a per-epoch")
    print("training/validation loss log. To create the loss-curves figure,")
    print("you have two options:")
    print()
    print("OPTION 1 (best): Re-run training, saving losses this time.")
    print("  Add this to train_path_c.py inside the training loop:")
    print()
    print("      losses = {'train': [], 'val': []}")
    print("      for epoch in range(num_epochs):")
    print("          train_loss = ... # per-epoch training loss")
    print("          val_loss   = ... # per-epoch validation loss")
    print("          losses['train'].append(train_loss)")
    print("          losses['val'].append(val_loss)")
    print("      with open(fold_dir / 'loss_history.json', 'w') as f:")
    print("          json.dump(losses, f)")
    print()
    print("  Then re-run training and re-run this plot script.")
    print()
    print("OPTION 2 (faster): Skip the loss-curves figure.")
    print("  Drop figure 2.9 from the thesis. Total figures becomes 15.")
    print()
    sys.exit(1)

# --- Plot ---
n_folds = len(fold_data)
fig, axes = plt.subplots(1, n_folds, figsize=(4 * n_folds, 4.5),
                         sharey=True)
if n_folds == 1:
    axes = [axes]

colors = plt.cm.tab10(np.arange(5))

for idx, (fold, data) in enumerate(sorted(fold_data.items())):
    ax = axes[idx]
    ep = data["epochs"]
    tr = data["train"]
    va = data["val"]
    c = colors[fold]

    ax.plot(ep, tr, color=c, linewidth=2, linestyle="-",  label="Training loss")
    ax.plot(ep, va, color=c, linewidth=2, linestyle="--", label="Validation loss",
            alpha=0.85)

    # Mark the best validation point
    if not np.all(np.isnan(va)):
        best_idx = np.nanargmin(va)
        best_val = va[best_idx]
        ax.plot(ep[best_idx], best_val, marker="*", markersize=12,
                color="gold", markeredgecolor="black", zorder=5,
                label=f"Best val = {best_val:.3f}")

    ax.set_title(f"Fold {fold}", fontsize=11)
    ax.set_xlabel("Epoch", fontsize=10)
    if idx == 0:
        ax.set_ylabel("Loss (MSE on \u03BC$_a$)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.suptitle("Training and validation loss curves across cross-validation folds (Configuration C)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"\nSaved: {OUT_PATH}")