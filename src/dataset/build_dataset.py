# build_dataset.py
# Builds the dataset .npz files for all phantoms (P01-P20).
#
# Updates from previous version:
#  - Column names: 'mua' and 'mus' (not 'mua_cm' / 'musp_cm') to match new materials.csv
#  - Handles inclusion_centers.json with mixed naming (Scan_N for old, PNN for new)
#  - P20 (no-inclusion phantom): segmentation has only background, mua_map is uniform.
#    Marked with 'is_sanity_check' flag for downstream filtering during training.

import json
from pathlib import Path
import numpy as np
import pandas as pd

# -------- CONFIG --------
ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
RECON_DIR = ROOT / "reconstructions"
OUTPUT_DIR = ROOT / "dataset"
MATERIALS_CSV = ROOT / "materials_mm.csv"
PHANTOMS_CSV = ROOT / "phantoms.csv"
INCLUSION_CENTERS = ROOT / "inclusion_centers.json"

PHANTOM_DIAMETER_M = 0.020
INCLUSION_DIAMETER_M = 0.005

FOV_M = 0.025
N_PIXELS = 288
# ------------------------

OUTPUT_DIR.mkdir(exist_ok=True)

materials = pd.read_csv(MATERIALS_CSV, encoding="utf-8-sig")
materials.columns = [c.strip() for c in materials.columns]
materials["material_id"] = materials["material_id"].str.strip()

phantoms = pd.read_csv(PHANTOMS_CSV, encoding="utf-8-sig")
phantoms.columns = [c.strip() for c in phantoms.columns]
for col in ["scan_folder", "bg_material", "inc_material", "inc_depth"]:
    phantoms[col] = phantoms[col].astype(str).str.strip()

centers = json.loads(INCLUSION_CENTERS.read_text())

# Verify which mua/musp column names the materials.csv actually has
mua_col = "mua" if "mua" in materials.columns else "mua_cm"
musp_col = "mus" if "mus" in materials.columns else ("musp" if "musp" in materials.columns else "mus_cm")
print(f"Using materials columns: {mua_col!r} for mua, {musp_col!r} for musp")

print(f"Materials: {sorted(materials['material_id'].unique())}")
print(f"Phantoms: {phantoms['phantom_id'].tolist()}")
print(f"Inclusion centers loaded for: {sorted(centers.keys())}")
print()

PIX_PER_M = N_PIXELS / FOV_M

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

PHANTOM_CENTER = (N_PIXELS / 2, N_PIXELS / 2)

def get_material_values(material_id, wavelength_nm):
    row = materials[(materials["material_id"] == material_id) &
                    (materials["wavelength_nm"] == int(round(wavelength_nm)))]
    if len(row) == 0:
        raise KeyError(f"No DIS values for {material_id} @ {wavelength_nm} nm")
    return float(row[mua_col].iloc[0]), float(row[musp_col].iloc[0])

def lookup_center(scan_folder, phantom_id):
    """Try multiple key forms for inclusion_centers.json."""
    candidates = [
        scan_folder,                # e.g. "Scan_11"
        f"P{phantom_id:02d}",       # e.g. "P11"
        f"P{phantom_id}",           # e.g. "P11" without leading zero
    ]
    for k in candidates:
        if k in centers:
            return centers[k]
    return None

total_samples = 0
phantom_summary = []

for _, ph in phantoms.iterrows():
    pid = int(ph["phantom_id"])
    scan = ph["scan_folder"]
    bg_id = ph["bg_material"]
    inc_id = ph["inc_material"]

    recon_path = RECON_DIR / f"{scan}_recon.npz"
    if not recon_path.exists():
        print(f"SKIP phantom {pid}: {recon_path.name} not found")
        continue

    is_sanity_check = (bg_id == inc_id)  # P20: BG and "inc" are the same material
    inc_center = lookup_center(scan, pid) if not is_sanity_check else None

    if (not is_sanity_check) and (inc_center is None):
        print(f"SKIP phantom {pid}: no inclusion center for {scan} or P{pid:02d}")
        continue

    seg = make_segmentation(PHANTOM_CENTER, inc_center, has_inclusion=not is_sanity_check)
    bg_pixels = int(np.sum(seg == 1))
    inc_pixels = int(np.sum(seg == 2))

    rd = np.load(recon_path)
    recon_data = rd["recon"]
    wavelengths = rd["wavelengths"]
    n_z, n_wl = recon_data.shape[:2]

    flag = " [SANITY CHECK - no inclusion]" if is_sanity_check else ""
    inc_xy = (int(inc_center[0]), int(inc_center[1])) if inc_center else "(none)"
    print(f"P{pid:02d} ({scan}): {n_z}z x {n_wl}wl, "
          f"BG={bg_id}, INC={inc_id}, depth={ph['inc_depth']}, "
          f"inc_center={inc_xy}, bg_px={bg_pixels}, inc_px={inc_pixels}{flag}")

    for z_idx in range(n_z):
        for wl_idx in range(n_wl):
            wl_nm = float(wavelengths[wl_idx])
            recon_img = recon_data[z_idx, wl_idx]

            mua_bg, musp_bg = get_material_values(bg_id, wl_nm)
            mua_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)
            musp_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)
            mua_map[seg == 1] = mua_bg
            musp_map[seg == 1] = musp_bg

            if not is_sanity_check:
                mua_inc, musp_inc = get_material_values(inc_id, wl_nm)
                mua_map[seg == 2] = mua_inc
                musp_map[seg == 2] = musp_inc

            fluence_map = np.zeros((N_PIXELS, N_PIXELS), dtype=np.float32)

            wl_int = int(round(wl_nm))
            out_name = f"P{pid:02d}_z{z_idx}_wl{wl_int}.npz"
            out_path = OUTPUT_DIR / out_name

            np.savez_compressed(
                out_path,
                features_das=recon_img.astype(np.float32),
                features_sim=recon_img.astype(np.float32),
                mua=mua_map,
                musp=musp_map,
                fluence=fluence_map,
                segmentation=seg.astype(np.int32),
                phantom_id=pid,
                z_idx=z_idx,
                wavelength_nm=wl_nm,
                bg_material=bg_id,
                inc_material=inc_id,
                inc_depth=ph["inc_depth"],
                inclusion_center_xy=np.asarray(
                    inc_center if inc_center else (np.nan, np.nan), dtype=np.float32),
                is_sanity_check=is_sanity_check,
            )
            total_samples += 1

    phantom_summary.append({
        "phantom_id": pid, "scan": scan, "z_count": n_z, "wl_count": n_wl,
        "bg": bg_id, "inc": inc_id, "depth": ph["inc_depth"],
        "inc_center": inc_center, "bg_pixels": bg_pixels, "inc_pixels": inc_pixels,
        "is_sanity_check": is_sanity_check,
    })

print()
print(f"Total samples written: {total_samples}")
print(f"Output dir: {OUTPUT_DIR}")
print()

n_train_phantoms = sum(1 for p in phantom_summary if not p["is_sanity_check"])
n_sanity = sum(1 for p in phantom_summary if p["is_sanity_check"])
print(f"Phantoms processed: {len(phantom_summary)} total")
print(f"  Training/validation: {n_train_phantoms}")
print(f"  Sanity check (no inclusion): {n_sanity}")