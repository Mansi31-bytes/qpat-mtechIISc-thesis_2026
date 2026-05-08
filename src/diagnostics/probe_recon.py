# probe_recon.py
from pathlib import Path
import patato as pat
from patato.io.ithera.read_ithera import iTheraMSOT
from patato.recon import ReferenceBackprojection

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
folder = ROOT / "Scan_1"

pa = pat.PAData(iTheraMSOT(str(folder)))
recon = ReferenceBackprojection(field_of_view=(0.025, 0.0, 0.025),
                                 n_pixels=(288, 1, 288))
result = recon.run(pa.get_time_series(), pa, speed_of_sound=1500.0)

print("Type:", type(result))
print("Length:", len(result) if hasattr(result, "__len__") else "n/a")

if isinstance(result, tuple):
    for i, item in enumerate(result):
        print(f"--- result[{i}] ---")
        print(f"  type: {type(item)}")
        if hasattr(item, "shape"):
            print(f"  shape: {item.shape}")
        if hasattr(item, "raw_data"):
            print(f"  has .raw_data, shape: {item.raw_data.shape}")
        if hasattr(item, "values"):
            try:
                print(f"  has .values, shape: {item.values.shape}")
            except Exception:
                pass