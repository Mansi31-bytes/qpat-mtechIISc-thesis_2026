# verify_materials_format.py
import pandas as pd
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
mat = pd.read_csv(ROOT / "materials_mm.csv")

print("Columns:", list(mat.columns))
print(f"Total rows: {len(mat)}")
print(f"Unique materials: {sorted(mat['material_id'].unique())}")
print()

# Check expected entries
required = ["BG", "INC_1", "INC_2", "INC_3", "INC_4", "INC_5",
            "INC_6", "INC_7", "INC_8", "INC_9", "INC_10",
            "INC_11", "INC_12", "INC_13", "INC_14"]
for r in required:
    if r not in mat["material_id"].unique():
        print(f"  MISSING: {r}")
    else:
        rows = len(mat[mat["material_id"]==r])
        bg800 = mat[(mat["material_id"]==r) & (mat["wavelength_nm"]==800)]
        if len(bg800) > 0:
            mua_col = "mua" if "mua" in mat.columns else "mua_cm"
            print(f"  {r}: {rows} wavelengths, mua@800 = {bg800.iloc[0][mua_col]:.3f} cm-1")
print()
print("If all materials present and µa values look right, materials.csv is good.")