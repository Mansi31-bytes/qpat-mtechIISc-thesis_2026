# reconstruct_all.py
# Batch-reconstruct phantom scans with proper preprocessing.
# patato 0.6.1.

from pathlib import Path
import numpy as np
import patato as pat
from patato.io.ithera.read_ithera import iTheraMSOT
from patato import DefaultMSOTPreProcessor, ReferenceBackprojection

# -------- CONFIG --------
ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUTPUT_DIR = ROOT / "reconstructions"
FOV = 0.025               # 25 mm field of view
N_PIXELS = 288
SPEED_OF_SOUND = 1500.0   # m/s

LOW_CUTOFF_HZ = 5e3
HIGH_CUTOFF_HZ = 7e6

ONLY_SCAN_1 = False       # set False after Scan_1 looks correct
# ------------------------

OUTPUT_DIR.mkdir(exist_ok=True)

scan_folders = sorted(
    [p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("Scan_")],
    key=lambda p: int(p.name.split("_")[1])
)
if ONLY_SCAN_1:
    scan_folders = [p for p in scan_folders if p.name == "Scan_1"]

print(f"Will process {len(scan_folders)} scan folder(s).")
for s in scan_folders:
    print(f"  {s.name}")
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

    pa = pat.PAData(iTheraMSOT(str(folder)))
    ts = pa.get_time_series()
    wls = pa.get_wavelengths()
    print(f"  Time-series shape (raw): {ts.raw_data.shape}")

    print(f"  Preprocessing...", end=" ", flush=True)
    pre_result = preproc.run(ts, pa)
    ts_clean = pre_result[0]
    print(f"done. shape: {ts_clean.raw_data.shape}, "
          f"range: [{ts_clean.raw_data.min():.3g}, {ts_clean.raw_data.max():.3g}]")

    print(f"  Reconstructing...", end=" ", flush=True)
    rec_result = recon.run(ts_clean, pa, speed_of_sound=SPEED_OF_SOUND)
    rec_obj = rec_result[0]
    rec_array = np.squeeze(rec_obj.raw_data)
    print(f"done. shape: {rec_array.shape}, "
          f"range: [{rec_array.min():.3g}, {rec_array.max():.3g}]")

    try:
        z_pos = np.asarray(pa.get_z_positions()).mean(axis=1)
    except Exception:
        z_pos = np.array([0.0, 2.0, 4.0, 5.99])

    out_path = OUTPUT_DIR / f"{folder.name}_recon.npz"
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
    print(f"  Saved -> {out_path.name} ({out_path.stat().st_size/1e6:.1f} MB)")

print("\nDone.")