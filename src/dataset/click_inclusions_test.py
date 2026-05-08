# click_inclusions_test.py
# Click inclusion centers for the 4 test phantoms T1-T4.
# Saves to inclusion_centers_test.json (separate from training centers).

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
RECON_DIR = ROOT / "reconstructions"
JSON_PATH = ROOT / "inclusion_centers_test.json"

TEST_PHANTOMS = [
    ("T1", "Scan_1_test"),
    ("T2", "Scan_2_test"),
    ("T3", "Scan_3_test"),
    ("T4", "Scan_4_test"),
]
WAVELENGTH_TARGET = 800
Z_INDEX = 0

if JSON_PATH.exists():
    centers = json.loads(JSON_PATH.read_text())
    print(f"Loaded existing test centers: {list(centers.keys())}")
else:
    centers = {}
    print("Starting fresh inclusion_centers_test.json")

for tid, scan_folder in TEST_PHANTOMS:
    if tid in centers:
        print(f"  {tid} already clicked at {centers[tid]}; skipping. Delete from JSON to redo.")
        continue

    recon_path = RECON_DIR / f"{scan_folder}_recon.npz"
    if not recon_path.exists():
        print(f"  {tid}: missing recon file {recon_path.name}, skipping.")
        continue

    d = np.load(recon_path)
    recon = d["recon"]
    wls = d["wavelengths"]
    wl_idx = int(np.argmin(np.abs(np.asarray(wls) - WAVELENGTH_TARGET)))
    img = recon[Z_INDEX, wl_idx] if recon.ndim == 4 else recon[wl_idx]

    print(f"\n  {tid}: showing recon at z={Z_INDEX}, wl={wls[wl_idx]:.0f} nm")
    print("    Click the INCLUSION CENTER. Close the window when done.")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap="gray")
    ax.set_title(f"{tid} ({scan_folder}) - Click inclusion center, then close window")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")

    clicked = []
    def on_click(event):
        if event.xdata is not None and event.ydata is not None:
            clicked.append((float(event.xdata), float(event.ydata)))
            ax.plot(event.xdata, event.ydata, "r+", markersize=20, markeredgewidth=2)
            ax.set_title(f"{tid} - clicked at ({event.xdata:.1f}, {event.ydata:.1f}). Close to confirm.")
            fig.canvas.draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()

    if not clicked:
        print(f"    No click recorded for {tid}, skipping.")
        continue

    cx, cy = clicked[-1]
    centers[tid] = [round(cx, 2), round(cy, 2)]
    print(f"    Saved {tid}: x={cx:.1f}, y={cy:.1f}")

    JSON_PATH.write_text(json.dumps(centers, indent=2))

print("\nFinal inclusion_centers_test.json:")
print(json.dumps(centers, indent=2))
print(f"\nTotal test phantoms with centers: {len(centers)}")