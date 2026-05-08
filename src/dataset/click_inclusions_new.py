# click_inclusions_new.py
# For each new phantom (P11-P20), open the recon at z=0, wavelength=800nm, and
# let the user click the inclusion center. Append to inclusion_centers.json.

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
RECON_DIR = ROOT / "reconstructions"
JSON_PATH = ROOT / "inclusion_centers.json"

PHANTOM_RANGE = range(11, 21)
WAVELENGTH_TARGET = 800
Z_INDEX = 0

if JSON_PATH.exists():
    centers = json.loads(JSON_PATH.read_text())
    print(f"Loaded existing centers: {list(centers.keys())}")
else:
    centers = {}
    print("Starting fresh inclusion_centers.json")

for pid in PHANTOM_RANGE:
    key = f"P{pid:02d}"
    if key in centers:
        print(f"  {key} already clicked at {centers[key]}; skipping. Delete from JSON to redo.")
        continue

    recon_path = RECON_DIR / f"Scan_{pid}_recon.npz"
    if not recon_path.exists():
        print(f"  {key}: missing recon file {recon_path.name}, skipping.")
        continue

    d = np.load(recon_path)
    recon = d["recon"]
    wls = d["wavelengths"]

    # Find the wavelength closest to 800 nm
    wl_idx = int(np.argmin(np.abs(np.asarray(wls) - WAVELENGTH_TARGET)))
    img = recon[Z_INDEX, wl_idx] if recon.ndim == 4 else recon[wl_idx]

    print(f"\n  {key}: showing recon at z={Z_INDEX}, wl={wls[wl_idx]:.0f} nm")
    print("    Click the INCLUSION CENTER. Close the window when done.")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{key} - Click inclusion center, then close window")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")

    clicked = []
    def on_click(event):
        if event.xdata is not None and event.ydata is not None:
            clicked.append((float(event.xdata), float(event.ydata)))
            ax.plot(event.xdata, event.ydata, "r+", markersize=20, markeredgewidth=2)
            ax.set_title(f"{key} - clicked at ({event.xdata:.1f}, {event.ydata:.1f}). Close to confirm.")
            fig.canvas.draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()

    if not clicked:
        print(f"    No click recorded for {key}, skipping.")
        continue

    cx, cy = clicked[-1]
    centers[key] = [round(cx, 2), round(cy, 2)]
    print(f"    Saved {key}: x={cx:.1f}, y={cy:.1f}")

    JSON_PATH.write_text(json.dumps(centers, indent=2))

print("\nFinal inclusion_centers.json:")
print(json.dumps(centers, indent=2))
print(f"\nTotal phantoms with centers: {len(centers)}")