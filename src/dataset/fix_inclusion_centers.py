# fix_inclusion_centers.py
# Normalize the inclusion_centers.json so all keys use "P01" through "P20" format.

import json
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
JSON_PATH = ROOT / "inclusion_centers.json"

centers = json.loads(JSON_PATH.read_text())
normalized = {}

for key, val in centers.items():
    if key.startswith("Scan_"):
        # "Scan_1" -> "P01", "Scan_10" -> "P10"
        n = int(key.split("_")[1])
        new_key = f"P{n:02d}"
    elif key.startswith("P"):
        # "P11" -> "P11", but ensure 2-digit format
        n = int(key[1:])
        new_key = f"P{n:02d}"
    else:
        new_key = key
    normalized[new_key] = val

# Sort by phantom number
sorted_norm = dict(sorted(normalized.items(), key=lambda kv: int(kv[0][1:])))

JSON_PATH.write_text(json.dumps(sorted_norm, indent=2))

print("Normalized inclusion_centers.json:")
print(json.dumps(sorted_norm, indent=2))
print(f"\nTotal phantoms: {len(sorted_norm)}")
print(f"Missing: P20 (no-inclusion sanity-check phantom — expected, no click needed)")
