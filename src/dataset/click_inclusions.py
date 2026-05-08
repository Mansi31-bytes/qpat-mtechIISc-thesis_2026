# click_inclusions.py
# Click once on the inclusion center for each phantom.
# Saves results to inclusion_centers.json.

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Circle

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
RECON_DIR = ROOT / "reconstructions"
OUT_FILE = ROOT / "inclusion_centers.json"

files = sorted(RECON_DIR.glob("Scan_*_recon.npz"),
               key=lambda p: int(p.stem.split("_")[1]))

# Load existing centers if present (so you can resume / fix individual phantoms)
if OUT_FILE.exists():
    centers = json.loads(OUT_FILE.read_text())
    print(f"Loaded existing centers for: {sorted(centers.keys())}")
else:
    centers = {}

print("\nINSTRUCTIONS:")
print("  - For each phantom, a window will open showing 800nm @ z=0")
print("  - LEFT CLICK once on the center of the bright/dark inclusion blob")
print("  - The window will close automatically and move to the next phantom")
print("  - Press 'q' or close window to skip a phantom")
print("  - Press 's' (skip) to keep an existing saved center for that phantom")
print()

def get_click(img, title):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="gray")
    ax.set_title(title + "\nLEFT-CLICK on inclusion center  |  q=skip  |  s=keep existing")

    h, w = img.shape
    # Show center crosshair + expected geometry
    ax.axhline(h/2, color="red", linewidth=0.5, alpha=0.4)
    ax.axvline(w/2, color="red", linewidth=0.5, alpha=0.4)
    fov_mm = 25.0
    px_per_mm = w / fov_mm
    ax.add_patch(Circle((w/2, h/2), 10*px_per_mm, fill=False, color="cyan", linewidth=1.0, alpha=0.5))

    result = {"action": None, "xy": None}

    def on_click(event):
        if event.button == 1 and event.inaxes is ax:  # left click
            result["action"] = "click"
            result["xy"] = (float(event.xdata), float(event.ydata))
            plt.close(fig)

    def on_key(event):
        if event.key == "q":
            result["action"] = "skip"
            plt.close(fig)
        elif event.key == "s":
            result["action"] = "keep_existing"
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return result

for f in files:
    scan_name = f.stem.replace("_recon", "")  # e.g. "Scan_1"
    d = np.load(f)
    wls = d["wavelengths"]
    idx_800 = int(np.argmin(np.abs(wls - 800)))
    img = d["recon"][0, idx_800]   # z=0, 800 nm

    existing = centers.get(scan_name)
    title = f"{scan_name}"
    if existing:
        title += f"  (existing: x={existing[0]:.0f}, y={existing[1]:.0f})"

    res = get_click(img, title)

    if res["action"] == "click":
        centers[scan_name] = list(res["xy"])
        print(f"  {scan_name}: ({res['xy'][0]:.1f}, {res['xy'][1]:.1f})")
    elif res["action"] == "skip":
        print(f"  {scan_name}: SKIPPED (no center saved)")
    elif res["action"] == "keep_existing":
        if existing:
            print(f"  {scan_name}: kept existing ({existing[0]:.1f}, {existing[1]:.1f})")
        else:
            print(f"  {scan_name}: SKIPPED (no existing to keep)")
    else:
        print(f"  {scan_name}: window closed, no action")

OUT_FILE.write_text(json.dumps(centers, indent=2))
print(f"\nSaved {len(centers)} centers to {OUT_FILE}")
print("You can re-run this script to fix individual phantoms; existing values are loaded.")