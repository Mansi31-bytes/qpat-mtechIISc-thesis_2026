# prepare_zaveraged_dataset.py
# Collapse 1218 (phantom, z, wavelength) samples into 210 (phantom, wavelength) samples
# by averaging features_das across z-slices. Re-saves to dataset_zavg/.

from pathlib import Path
import numpy as np
import re
from collections import defaultdict

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
SRC = ROOT / "dataset"
DST = ROOT / "dataset_zavg"
DST.mkdir(exist_ok=True)

# Group files by (phantom_id, wavelength)
files = sorted(SRC.glob("P*_z*_wl*.npz"))
groups = defaultdict(list)
for f in files:
    m = re.match(r"P(\d+)_z(\d+)_wl(\d+)\.npz", f.name)
    if not m: continue
    pid, z, wl = int(m.group(1)), int(m.group(2)), int(m.group(3))
    groups[(pid, wl)].append((z, f))

print(f"Found {len(files)} samples; collapsing to {len(groups)} (phantom, wavelength) groups.")

count = 0
for (pid, wl), file_list in sorted(groups.items()):
    file_list.sort()  # by z
    # Load all z-slices for this (pid, wl)
    feats = []
    template = None
    for z, f in file_list:
        d = np.load(f, allow_pickle=True)
        feats.append(d["features_das"])
        if template is None:
            template = {k: d[k] for k in d.keys()}
    feats = np.stack(feats, axis=0)
    avg_feat = feats.mean(axis=0).astype(np.float32)

    out = DST / f"P{pid:02d}_wl{wl}.npz"
    np.savez_compressed(
        out,
        features_das=avg_feat,
        features_sim=avg_feat,                      # placeholder
        mua=template["mua"],
        musp=template["musp"],
        fluence=template["fluence"],
        segmentation=template["segmentation"],
        phantom_id=template["phantom_id"],
        wavelength_nm=template["wavelength_nm"],
        bg_material=template["bg_material"],
        inc_material=template["inc_material"],
        inc_depth=template["inc_depth"],
        n_z_averaged=len(file_list),
    )
    count += 1

print(f"Wrote {count} files to {DST}")