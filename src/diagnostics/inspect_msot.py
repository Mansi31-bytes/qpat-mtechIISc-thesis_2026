# inspect_msot.py
from pathlib import Path
import patato as pat
from patato.io.ithera.read_ithera import iTheraMSOT

# ---- EDIT THIS to ONE phantom folder ----
MSOT_FOLDER = r"E:\Mansi mtech New\26.4.26  phantom scans\Scan_1"
# -----------------------------------------

msot_files = list(Path(MSOT_FOLDER).rglob("*.msot"))
print(f"Found {len(msot_files)} .msot files in {MSOT_FOLDER}")
for f in msot_files:
    print(f"  {f}")

if not msot_files:
    raise SystemExit("No .msot found.")

# The folder containing the .msot file is what iTheraMSOT expects
scan_folder = str(msot_files[0].parent)
print(f"\nLoading from: {scan_folder}")

reader = iTheraMSOT(scan_folder)
pa = pat.PAData(reader)

print("\n=== Scan metadata ===")
try:
    print(f"Scan name:        {pa.get_scan_name()}")
except Exception as e:
    print(f"  (scan name unavailable: {e})")

wls = pa.get_wavelengths()
print(f"Wavelengths (nm): {wls}")
print(f"# wavelengths:    {len(wls)}")

ts = pa.get_time_series()
print(f"\n=== Raw signals ===")
print(f"Shape: {ts.raw_data.shape}   (expected ~ frames, wavelengths, 256, ~2030)")
print(f"Dtype: {ts.raw_data.dtype}")

print(f"\n=== Reconstructions present? ===")
try:
    recons = pa.get_scan_reconstructions()
    if recons:
        for name, recon in recons.items():
            print(f"  {name}: shape={recon.raw_data.shape}")
    else:
        print("  None embedded in the .msot — we'll reconstruct from raw signals.")
except Exception as e:
    print(f"  (couldn't read reconstructions: {e})")

try:
    print(f"\n=== Sampling ===")
    print(f"Sampling frequency: {pa.get_sampling_frequency()} Hz")
except Exception:
    pass