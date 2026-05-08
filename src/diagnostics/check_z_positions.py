# check_z_positions.py
from pathlib import Path
import patato as pat
from patato.io.ithera.read_ithera import iTheraMSOT

scan_folder = r"E:\Mansi mtech New\26.4.26  phantom scans\Scan_1"
pa = pat.PAData(iTheraMSOT(scan_folder))

print("Time series shape:", pa.get_time_series().raw_data.shape)
# Frame dimension = number of z-positions OR number of repeats per position

# Try to access the scan geometry
try:
    print("Z positions:", pa.get_z_positions())
except Exception as e:
    print(f"get_z_positions not available: {e}")

# Inspect the first frame's metadata if possible
try:
    meta = pa.get_overall_correction_factor()
    print("Correction factor shape:", meta.shape if hasattr(meta, "shape") else meta)
except Exception:
    pass

# Try reading the .msot XML directly for scan geometry
import xml.etree.ElementTree as ET
msot_xml = next(Path(scan_folder).glob("*.msot"))
tree = ET.parse(msot_xml)
root = tree.getroot()

# Look for scan frames / positions
print("\n--- Scanning .msot XML for z-position info ---")
for elem in root.iter():
    tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
    if any(kw in tag.lower() for kw in ["frame", "position", "scan", "z"]):
        print(f"<{tag}> attribs={elem.attrib} text={elem.text[:100] if elem.text else ''}")