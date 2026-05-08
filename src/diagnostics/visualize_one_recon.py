# visualize_one_recon.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

d = np.load(Path(r"E:\Mansi mtech New\26.4.26  phantom scans\reconstructions\Scan_1_recon.npz"))
print("recon shape:", d["recon"].shape)
print("wavelengths:", d["wavelengths"])
print("z positions:", d["z_positions"])
print(f"recon range: {d['recon'].min():.4g} to {d['recon'].max():.4g}")

# Find 800 nm index
idx_800 = int(np.argmin(np.abs(d["wavelengths"] - 800)))
print(f"800 nm at index {idx_800}, actual wavelength {d['wavelengths'][idx_800]}")

# Plot all 4 z-slices at 800 nm
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for z in range(4):
    img = d["recon"][z, idx_800]
    axes[z].imshow(img, cmap="gray")
    axes[z].set_title(f"z={d['z_positions'][z]:.2f} mm @ 800 nm")
    plt.colorbar(axes[z].images[0], ax=axes[z], fraction=0.046)
plt.suptitle("Scan_1 reconstructions across z-positions")
plt.tight_layout()
plt.savefig("recon_check.png", dpi=100)
plt.show()
print("Saved recon_check.png")