from pathlib import Path
import numpy as np
import torch

class PhantomDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir):
        self.root = Path(root_dir)
        self.groups = self._group_files()

        print(f"\n✅ Dataset: {self.root}")
        print(f"✅ Total phantoms: {len(self.groups)}\n")

    def _group_files(self):
        files = sorted(self.root.glob("*.npz"))

        print(f"🔍 Found {len(files)} wavelength files")

        if len(files) == 0:
            raise RuntimeError("❌ No .npz files found!")

        groups = {}

        for f in files:
            d = np.load(f, allow_pickle=True)

            # works for both P and T
            pid = str(d["phantom_id"].item())

            groups.setdefault(pid, []).append(f)

        # sort wavelengths inside each phantom
        grouped = [sorted(v) for v in groups.values()]

        return grouped

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        files = self.groups[idx]

        imgs = []
        gt = None
        seg = None

        for f in files:
            d = np.load(f, allow_pickle=True)

            imgs.append(d["features_das"].astype(np.float32))

            if gt is None:
                gt = d["mua"].astype(np.float32)
                seg = d["segmentation"].astype(np.int32)

        x = np.stack(imgs, axis=0)

        # ✅ keep scale information
        x = x / (np.max(np.abs(x)) + 1e-6)
        return (
            torch.from_numpy(x),
            torch.from_numpy(gt),
            torch.from_numpy(seg),
        )
    