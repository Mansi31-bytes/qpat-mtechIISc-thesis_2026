# train_path_c.py
# 5-fold CV training of RegressionUNet from scratch on z-averaged phantom data.
# Uses 19 train+val phantoms (P01-P19); P20 (sanity-check, no inclusion) is excluded.

import sys, json, time, csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
sys.path.insert(0, str(ROOT / "paper_repo"))
from utils.networks import RegressionUNet

# -------- CONFIG --------
DATASET_DIR  = ROOT / "dataset_zavg"
WEIGHTS_DIR  = ROOT / "path_c_weights_v2"   # NEW directory so old v1 isn't overwritten
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS       = 30
BATCH_SIZE   = 8
LR           = 1e-4
GRAD_CLIP    = 1.0
NUM_WORKERS  = 0

# Phantom IDs that are sanity-check / excluded from training entirely
EXCLUDE_PHANTOMS = {20}

# Fold assignments: each fold validates on these phantom IDs, trains on the rest.
# 4 phantoms per fold for folds 0-3, 3 phantoms for fold 4.
FOLDS = {
    0: [1, 2, 11, 12],
    1: [3, 4, 13, 14],
    2: [5, 6, 15, 16],
    3: [7, 8, 17, 18],
    4: [9, 10, 19],
}
# ------------------------

WEIGHTS_DIR.mkdir(exist_ok=True)
print(f"Device: {DEVICE}")
print(f"Excluding phantoms: {sorted(EXCLUDE_PHANTOMS)}")
print(f"Fold structure:")
for f, v in FOLDS.items():
    print(f"  fold {f}: validate on phantoms {v}")
print()

# ---------- Dataset ----------
class PhantomDataset(Dataset):
    def __init__(self, files, mean_signal, std_signal, mean_mua, std_mua, augment=False):
        imgs, muas = [], []
        for f in files:
            d = np.load(f, allow_pickle=True)
            imgs.append(d["features_das"])
            muas.append(d["mua"])
        imgs = np.array(imgs, dtype=np.float32)
        muas = np.array(muas, dtype=np.float32)

        if augment:
            imgs = np.concatenate([imgs, imgs[:, :, ::-1].copy()], axis=0)
            muas = np.concatenate([muas, muas[:, :, ::-1].copy()], axis=0)

        imgs = (imgs - mean_signal) / std_signal
        muas = (muas - mean_mua) / std_mua

        self.imgs = torch.from_numpy(imgs).unsqueeze(1)
        self.muas = torch.from_numpy(muas).unsqueeze(1)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i], self.muas[i]

def get_phantom_id(filename):
    """Extract phantom ID from 'P##_wl###.npz'."""
    return int(filename.stem.split("_")[0][1:])

def split_files(all_files, val_pids, exclude_pids):
    train, val = [], []
    for f in all_files:
        pid = get_phantom_id(f)
        if pid in exclude_pids:
            continue
        if pid in val_pids:
            val.append(f)
        else:
            train.append(f)
    return train, val

def compute_stats(files):
    sig, mua = [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        sig.append(d["features_das"].flatten())
        mua.append(d["mua"].flatten())
    sig = np.concatenate(sig); mua = np.concatenate(mua)
    return float(sig.mean()), float(sig.std()), float(mua.mean()), float(mua.std())

def train_fold(fold, train_files, val_files, fold_dir):
    fold_dir.mkdir(exist_ok=True)
    print(f"\n{'='*60}\nFold {fold}: {len(train_files)} train + {len(val_files)} val files")

    ms, ss, mm, sm = compute_stats(train_files)
    print(f"  Stats: signal mean={ms:.2f} std={ss:.2f} | mua mean={mm:.4f} std={sm:.4f}")
    (fold_dir / "norm_stats.json").write_text(json.dumps(
        {"mean_signal": ms, "std_signal": ss, "mean_mua": mm, "std_mua": sm}, indent=2))

    train_ds = PhantomDataset(train_files, ms, ss, mm, sm, augment=True)
    val_ds   = PhantomDataset(val_files,   ms, ss, mm, sm, augment=False)
    print(f"  Dataset sizes (after aug): train={len(train_ds)}, val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    model = RegressionUNet(out_channels=2).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    crit  = torch.nn.MSELoss()

    best_val = float("inf")
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0; n = 0
        t0 = time.time()
        for imgs, muas in train_loader:
            imgs, muas = imgs.to(DEVICE), muas.to(DEVICE)
            out = model(imgs)
            loss = crit(out[:, 0:1], muas)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            train_loss += loss.item() * imgs.size(0); n += imgs.size(0)
        train_loss /= n

        model.eval()
        val_loss = 0.0; n = 0
        with torch.no_grad():
            for imgs, muas in val_loader:
                imgs, muas = imgs.to(DEVICE), muas.to(DEVICE)
                out = model(imgs)
                loss = crit(out[:, 0:1], muas)
                val_loss += loss.item() * imgs.size(0); n += imgs.size(0)
        val_loss /= n
        sched.step(val_loss)

        elapsed = time.time() - t0
        cur_lr = opt.param_groups[0]["lr"]
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "lr": cur_lr, "elapsed_s": elapsed})

        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), fold_dir / "best_model.pt")
            marker = "  <-- best"
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  train={train_loss:.5f}  val={val_loss:.5f}  "
                  f"lr={cur_lr:.1e}  ({elapsed:.1f}s){marker}")

    with open(fold_dir / "losses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch","train_loss","val_loss","lr","elapsed_s"])
        w.writeheader(); [w.writerow(r) for r in log]
    print(f"  Best val_loss: {best_val:.5f}")
    print(f"  Saved: {fold_dir}/best_model.pt and losses.csv")
    return best_val

# ---------- Main ----------
all_files = sorted(DATASET_DIR.glob("P*_wl*.npz"))
print(f"Total z-averaged samples: {len(all_files)}")

t_start = time.time()
fold_results = {}
for fold, val_pids in FOLDS.items():
    train_files, val_files = split_files(all_files, val_pids, EXCLUDE_PHANTOMS)
    fold_dir = WEIGHTS_DIR / f"fold_{fold}"
    best = train_fold(fold, train_files, val_files, fold_dir)
    fold_results[fold] = best

print("\n" + "="*60)
print(f"All folds done in {(time.time()-t_start)/60:.1f} min")
for f, v in fold_results.items():
    print(f"  fold_{f} best val_loss: {v:.5f}")