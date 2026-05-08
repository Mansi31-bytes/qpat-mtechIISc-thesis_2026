# survey_patato_recons.py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Circle

RECON_DIR = Path(r"E:\Mansi mtech New\26.4.26  phantom scans\reconstructions")

files = sorted(RECON_DIR.glob("Scan_*_recon.npz"),
               key=lambda p: int(p.stem.split("_")[1]))

print(f"Found {len(files)} reconstructions")

fig, axes = plt.subplots(2, 5, figsize=(22, 10))
for i, f in enumerate(files):
    d = np.load(f)
    # Find 800 nm
    wls = d["wavelengths"]
    idx_800 = int(np.argmin(np.abs(wls - 800)))
    img = d["recon"][0, idx_800]   # z=0 slice, 800 nm
    
    ax = axes[i//5, i%5]
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{d['scan_name']} z=0, 800nm", fontsize=11)
    
    # Geometric center crosshair
    h, w = img.shape
    ax.axhline(h/2, color="red", linewidth=0.6, alpha=0.6)
    ax.axvline(w/2, color="red", linewidth=0.6, alpha=0.6)
    
    # Expected geometry
    fov_mm = 25.0
    px_per_mm = w / fov_mm
    phantom_r_px = 10.0 * px_per_mm  # 2 cm phantom = 10 mm radius
    inc_r_px = 2.5 * px_per_mm        # 0.5 cm inclusion = 2.5 mm radius
    
    ax.add_patch(Circle((w/2, h/2), phantom_r_px, fill=False, color="cyan", linewidth=1.5, alpha=0.7))
    ax.add_patch(Circle((w/2, h/2), inc_r_px, fill=False, color="lime", linewidth=1.8, alpha=0.9))
    
    ax.set_xticks([]); ax.set_yticks([])

plt.suptitle("All 10 phantoms — patato reconstructions @ z=0, 800 nm\n"
             "cyan = expected 2cm phantom outline, lime = expected 0.5cm centered inclusion",
             fontsize=13, y=1.00)
plt.tight_layout()
plt.savefig("patato_survey.png", dpi=100, bbox_inches="tight")
plt.show()