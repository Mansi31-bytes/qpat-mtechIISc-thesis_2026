# what_is_in_npz.py
import numpy as np

f = r"E:\Mansi mtech New\26.4.26  phantom scans\dataset\P03_z0_wl800.npz"
d = np.load(f, allow_pickle=True)

print("Keys (named arrays in the file):")
for k in d.keys():
    arr = d[k]
    if arr.shape == ():  # 0-d (scalar)
        print(f"  {k:25s}  scalar = {arr.item()!r}")
    else:
        print(f"  {k:25s}  shape={arr.shape}  dtype={arr.dtype}  range=[{arr.min():.4g}, {arr.max():.4g}]")