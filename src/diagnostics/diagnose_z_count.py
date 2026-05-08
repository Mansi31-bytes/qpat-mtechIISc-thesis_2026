# diagnose_z_count.py
import numpy as np
from pathlib import Path

DS = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\dataset")
RECON = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\reconstructions")

print("=== Per-phantom z-counts in dataset/ ===")
for pid in range(1, 11):
    z_indices = set()
    for f in DS.glob(f"P{pid:02d}_z*_wl*.npz"):
        z = int(f.stem.split("_z")[1].split("_")[0])
        z_indices.add(z)
    print(f"  P{pid:02d}: z values = {sorted(z_indices)}")

print("\n=== Per-phantom recon shapes ===")
for f in sorted(RECON.glob("Scan_*_recon.npz"), key=lambda p: int(p.stem.split("_")[1])):
    d = np.load(f)
    print(f"  {f.stem}: recon shape = {d['recon'].shape}, z_positions = {d['z_positions']}")