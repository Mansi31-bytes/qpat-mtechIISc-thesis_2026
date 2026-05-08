# build_test_dataset.py
# Build .npz test-set files for T1-T4 in dataset_test/ folder.
# Reads phantom_test.xlsx and material_test.xlsx (or _v2 versions).
# Falls back to materials.csv for BG values.

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
RECON_DIR = ROOT / "reconstructions"
OUTPUT_DIR = ROOT / "dataset_test"
OUTPUT_DIR.mkdir(exist_ok=True)

# Try v2 filenames first, fall back to base names
def find_file(*candidates):
    for c in candidates:
        p = ROOT / c
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found in {ROOT}")

PHANTOM_FILE = find_file("phantom_test_v2.xlsx", "phantom_test.xlsx")
MATERIAL_FILE = find_file("material_test_v2.xlsx", "material_test.xlsx")
TRAIN_MATERIAL_FILE = ROOT / "materials.csv"
INCLUSION_CENTERS = ROOT / "inclusion_centers_test.json"

print(f"Loading test phantoms: {PHANTOM_FILE.name}")
print(f"Loading test materials: {MATERIAL_FILE.name}")
print(f"Loading training materials (for BG): {TRAIN_MATERIAL_FILE.name}")

phantoms = pd.read_excel(PHANTOM_FILE)
phantoms.columns = [c.strip() for c in phantoms.columns]
for col in phantoms.columns:
    if phantoms[col].dtype == object:
        phantoms[col] = phantoms[col].astype(str).str.strip()

# Standardize column names that may differ
if "BG_material" in phantoms.columns and "bg_material" not in phantoms.columns:
    phantoms = phantoms.rename(columns={"BG_material": "bg_material"})

mat_test = pd.read_excel(MATERIAL_FILE)
mat_test.columns = [c.strip() for c in mat_test.columns]
mat_test["material_id"] = mat_test["material_id"].astype(str).str.strip()

mat_train = pd.read_csv(TRAIN_MATERIAL_FILE, encoding="utf-8-sig")
mat_train.columns = [c.strip() for c in mat_train.columns]
mat_train["material_id"] = mat_train["material_id"].astype(str).str.strip()

centers = json.loads(INCLUSION_CENTERS.read_text())

# Determine column names for mua/musp in each materials file
def find_col(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of {candidates} in columns: {list(df.columns)}")

mua_col_test = find_col(mat_test, "mua_cm", "mua")
musp_col_test = find_col(mat_test, "musp_cm", "mus_cm", "mus")
mua_col_train = find_col(mat_train, "mua_cm", "mua")
musp_col_train = find_col(mat_train, "mus_cm", "musp_cm", "mus")

print(f"Test material columns:  mua={mua_col_test!r}, musp={musp_col_test!r}")
print(f"Train material columns: mua={mua_col_train!r}, musp={musp_col_train!r}")
print()

PHANTOM_DIAMETER_M = 0.020
INCLUSION_DIAMETER_M = 0.005
FOV_M = 0.025
N_PIXELS = 288
PIX_PER_M = N_PIXELS / FOV_M
PHANTOM_CENTER = (N_PIXELS / 2, N_PIXELS / 2)

def make_segmentation(phantom_center_xy, inclusion_center_xy, has_inclusion=True):
    yy, xx = np.mgrid[0:N_PIXELS, 0:N_PIXELS]
    seg = np.zeros((N_PIXELS, N_PIXELS), dtype=np.int32)
    pcx, pcy = phantom_center_xy
    r_phantom_pix = (PHANTOM_DIAMETER_M / 2) * PIX_PER_M
    seg[(xx - pcx)**2 + (yy - pcy)**2 <= r_phantom_pix**2] = 1
    if has_inclusion and inclusion_center_xy is not None:
        icx, icy = inclusion_center_xy
        r_inc_pix = (INCLUSION_DIAMETER_M / 2) * PIX_PER_M
        seg[(xx - icx)**2 + (yy - icy)**2 <= r_inc_pix**2] = 2
    return seg

def get_material_values(material_id, wavelength_nm):
    """Look up in test materials first, then train materials."""
    wl = int(round(wavelength_nm))
    row = mat_test[(mat_test["material_id"] == material_id) & (mat_test["wavelength_nm"] == wl)]
    if len(row) > 0:
        return float(row[mua_col_test].iloc[0]), float(row[musp_col_test].iloc[0])
    row = mat_train[(mat_train["material_id"] == material_id) & (mat_train["wavelength_nm"] == wl)]
    if len(row) > 0:
        return float(row[mua_col_train].iloc[0]), float(row[musp_col_train].iloc[0])
    raise KeyError(f"No DIS values for {material_id} @ {wavelength_nm} nm in either CSV")

total_samples = 0
print(f"Building test dataset to {OUTPUT_DIR}\n")

for _, ph in phantoms.iterrows():
    tid = str(ph["phantom_id"]).strip()
    scan = str(ph["scan_folder"]).strip()
    bg_id = str(ph["bg_material"]).strip()
    inc_id = str(ph["inc_material"]).strip()

    recon_path = RECON_DIR / f"{scan}_recon.npz"
    if not recon_path.exists():
        print(f"SKIP {tid}: {recon_path.name} not found")
        continue

    if tid not in centers:
        print(f"SKIP {tid}: no inclusion center for {tid}")
        continue

    inc_center = centers[tid]
    seg = make_segmentation(PHANTOM_CENTER, inc_center, has_inclusion=True)
    bg_pixels = int(np.sum(seg == 1))
    inc_pixels = int(np.sum(seg == 2))

    rd = np.load(recon_path)
    recon_data = rd["recon"]
    wavelengths = rd["wavelengths"]
    n_z, n_wl = recon_data.shape[:2]

    print(f"{tid} ({scan}): {n_z}z x {n_wl}wl, BG={bg_id}, INC={inc_id}, "
          f"inc_center=({int(inc_center[0])}, {int(inc_center[1])}), "
          f"bg_px={bg_pixels}, inc_px={inc_pixels}")

    # Z-average across all z-positions for each wavelength
    for wl_idx in range(n_wl):
        wl_nm = float(wavelengths[wl_idx])
        # Average all z slices for this wavelength
        avg_recon = recon_data[:, wl_idx].mean(axis=0).astype(np.float32)

        mua_bg, musp_bg = get_material_values(bg_id, wl_nm)
        mua_inc, musp_inc = get_material_values(inc_id, wl_nm)

        mua_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)
        musp_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)
        mua_map[seg == 1] = mua_bg
        mua_map[seg == 2] = mua_inc
        musp_map[seg == 1] = musp_bg
        musp_map[seg == 2] = musp_inc
        fluence_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)

        wl_int = int(round(wl_nm))
        out_name = f"{tid}_wl{wl_int}.npz"
        out_path = OUTPUT_DIR / out_name

        np.savez_compressed(
            out_path,
            features_das=avg_recon,
            features_sim=avg_recon,
            mua=mua_map,
            musp=musp_map,
            fluence=fluence_map,
            segmentation=seg.astype(np.int32),
            phantom_id=tid,
            wavelength_nm=wl_nm,
            bg_material=bg_id,
            inc_material=inc_id,
            inc_depth=str(ph["inc_depth"]),
            inclusion_center_xy=np.asarray(inc_center, dtype=np.float32),
            n_z_averaged=n_z,
        )
        total_samples += 1

print(f"\nTotal test samples written: {total_samples}")
print(f"Output dir: {OUTPUT_DIR}")