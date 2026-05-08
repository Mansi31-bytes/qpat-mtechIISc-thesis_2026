# reconstruct_test.py
# Reconstruct the 4 test phantoms (Scan_1_test ... Scan_4_test) using the same
# patato pipeline as reconstruct_all.py / reconstruct_new.py.

from pathlib import Path
import numpy as np
import patato as pat
from patato.io.ithera.read_ithera import iTheraMSOT
from patato import DefaultMSOTPreProcessor, ReferenceBackprojection

# -------- CONFIG --------
ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUTPUT_DIR = ROOT / "reconstructions"
FOV = 0.025
N_PIXELS = 288
SPEED_OF_SOUND = 1500.0
LOW_CUTOFF_HZ = 5e3
HIGH_CUTOFF_HZ = 7e6
TEST_FOLDERS = ["Scan_1_test", "Scan_2_test", "Scan_3_test", "Scan_4_test"]
# ------------------------

OUTPUT_DIR.mkdir(exist_ok=True)

scan_folders = []
for name in TEST_FOLDERS:
    folder = ROOT / name
    if folder.exists() and folder.is_dir():
        scan_folders.append(folder)
    else:
        print(f"WARNING: folder not found: {folder}")

print(f"Will process {len(scan_folders)} test scan folder(s):")
for s in scan_folders:
    print(f"  {s}")
print()

preproc = DefaultMSOTPreProcessor(
    irf=False,
    hilbert=False,
    lp_filter=HIGH_CUTOFF_HZ,
    hp_filter=LOW_CUTOFF_HZ,
    time_factor=1,
    detector_factor=1,
)

recon = ReferenceBackprojection(
    field_of_view=(FOV, 0.0, FOV),
    n_pixels=(N_PIXELS, 1, N_PIXELS),
)

for idx, folder in enumerate(scan_folders):
    print(f"[{idx+1}/{len(scan_folders)}] {folder.name}")

    out_path = OUTPUT_DIR / f"{folder.name}_recon.npz"
    if out_path.exists():
        print(f"  Already reconstructed at {out_path.name}, skipping.")
        continue

    try:
        pa = pat.PAData(iTheraMSOT(str(folder)))
    except Exception as e:
        print(f"  FAILED to load: {e}")
        continue

    ts = pa.get_time_series()
    wls = pa.get_wavelengths()
    print(f"  Time-series shape (raw): {ts.raw_data.shape}")

    print("  Preprocessing...", end=" ", flush=True)
    pre_result = preproc.run(ts, pa)
    ts_clean = pre_result[0]
    rmin = float(ts_clean.raw_data.min())
    rmax = float(ts_clean.raw_data.max())
    print(f"done. shape: {ts_clean.raw_data.shape}, range: [{rmin:.3g}, {rmax:.3g}]")

    print("  Reconstructing...", end=" ", flush=True)
    rec_result = recon.run(ts_clean, pa, speed_of_sound=SPEED_OF_SOUND)
    rec_obj = rec_result[0]
    rec_array = np.squeeze(rec_obj.raw_data)
    rcmin = float(rec_array.min())
    rcmax = float(rec_array.max())
    print(f"done. shape: {rec_array.shape}, range: [{rcmin:.3g}, {rcmax:.3g}]")

    try:
        z_pos = np.asarray(pa.get_z_positions()).mean(axis=1)
    except Exception:
        z_pos = np.array([0.0, 2.0, 4.0, 5.99])

    np.savez_compressed(
        out_path,
        recon=rec_array.astype(np.float32),
        wavelengths=np.asarray(wls, dtype=np.float32),
        z_positions=z_pos,
        speed_of_sound=SPEED_OF_SOUND,
        fov_m=FOV,
        n_pixels=N_PIXELS,
        scan_name=folder.name,
        preproc_lowcut=LOW_CUTOFF_HZ,
        preproc_highcut=HIGH_CUTOFF_HZ,
    )
    file_mb = out_path.stat().st_size / 1e6
    print(f"  Saved -> {out_path.name} ({file_mb:.1f} MB)")

print()
print("Done.")