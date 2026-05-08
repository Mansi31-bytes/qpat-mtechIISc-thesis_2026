# probe_normalization.py
import numpy as np
from pathlib import Path

W = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\model_weights_experiment")
DS = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\dataset")

# Stats of the paper's normalized inputs (their validation fold)
stats_per_fold = []
for fold in range(5):
    f = W / f"fold_{fold}" / "data.npz"
    if not f.exists():
        continue
    d = np.load(f)
    inp = d["gt_inputs"]
    print(f"\nfold_{fold}: gt_inputs shape={inp.shape}")
    print(f"  range=[{inp.min():.4g}, {inp.max():.4g}]")
    print(f"  mean={inp.mean():.4g}, std={inp.std():.4g}")
    print(f"  per-sample mean range: [{inp.mean(axis=(1,2,3,4)).min():.4g}, "
          f"{inp.mean(axis=(1,2,3,4)).max():.4g}]")
    stats_per_fold.append((inp.mean(), inp.std()))

# Stats of YOUR raw reconstructions
print("\n" + "=" * 60)
print("Stats of YOUR features_das (raw, before any normalization)")
print("=" * 60)
my_files = sorted(DS.glob("P*_z*_wl*.npz"))[:50]  # sample first 50
all_my = []
for f in my_files:
    d = np.load(f)
    all_my.append(d["features_das"])
all_my = np.array(all_my)
print(f"My data: shape={all_my.shape}")
print(f"  range=[{all_my.min():.4g}, {all_my.max():.4g}]")
print(f"  mean={all_my.mean():.4g}, std={all_my.std():.4g}")

# What would z-score normalization produce?
my_z = (all_my - all_my.mean()) / all_my.std()
print(f"\nMy data z-scored (using own stats):")
print(f"  range=[{my_z.min():.4g}, {my_z.max():.4g}]")
print(f"  mean={my_z.mean():.4g}, std={my_z.std():.4g}")