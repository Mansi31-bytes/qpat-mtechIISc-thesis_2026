# find_predictions.py
# Searches the project tree for any prediction-related files.
# Also opens zero_shot_matrice.json and shows its structure.
#
# Run from project root:  python find_predictions.py

import json
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")

print("=" * 70)
print("Searching for prediction files")
print("=" * 70)

# Search for any .npz files containing 'pred' or 'prediction' in their name
patterns = ["**/predictions_*.npz", "**/*_predictions.npz", "**/pred_*.npz",
            "**/path_c_*.npz", "**/eval_*.npz", "**/ensemble_*.npz",
            "**/zero_shot_*.npz", "**/path_a_*.npz", "**/path_b_*.npz"]

found_files = []
for pattern in patterns:
    matches = list(ROOT.glob(pattern))
    for m in matches:
        if m.is_file():
            found_files.append(m)
            print(f"  Found: {m.relative_to(ROOT)} ({m.stat().st_size / 1024:.1f} KB)")

if not found_files:
    print("  No prediction .npz files found.")

print()
print("=" * 70)
print("All .npz files in project (might reveal hidden naming)")
print("=" * 70)
all_npz = sorted(ROOT.glob("**/*.npz"))
# Filter out per-sample dataset files (typically thousands of them)
non_dataset_npz = [p for p in all_npz
                   if not (p.name.startswith("P") and "_wl" in p.name)
                   and not (p.name.startswith("T") and "_wl" in p.name)]
for p in non_dataset_npz[:30]:  # show first 30
    print(f"  {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
if len(non_dataset_npz) > 30:
    print(f"  ... and {len(non_dataset_npz) - 30} more")

print()
print("=" * 70)
print("All .json files in project root")
print("=" * 70)
for p in sorted(ROOT.glob("*.json")):
    print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")

# Also check inside path_c_weights_v2
weights_dir = ROOT / "path_c_weights_v2"
if weights_dir.exists():
    print()
    print("=" * 70)
    print(f"Contents of path_c_weights_v2/")
    print("=" * 70)
    for p in sorted(weights_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")

# Open zero_shot_matrice.json
print()
print("=" * 70)
print("Structure of zero_shot_matrice.json")
print("=" * 70)
zsm = ROOT / "zero_shot_matrice.json"
if zsm.exists():
    with open(zsm, "r") as f:
        data = json.load(f)

    def describe(obj, depth=0, max_depth=3):
        indent = "  " * depth
        if depth > max_depth:
            print(f"{indent}...")
            return
        if isinstance(obj, dict):
            print(f"{indent}<dict, {len(obj)} keys>")
            for k in list(obj.keys())[:10]:
                print(f"{indent}  '{k}':")
                describe(obj[k], depth + 1, max_depth)
            if len(obj) > 10:
                print(f"{indent}  ... and {len(obj) - 10} more keys")
        elif isinstance(obj, list):
            print(f"{indent}<list, length {len(obj)}>")
            if len(obj) > 0:
                print(f"{indent}  [0]:")
                describe(obj[0], depth + 1, max_depth)
        elif isinstance(obj, (int, float)):
            print(f"{indent}<{type(obj).__name__}: {obj}>")
        elif isinstance(obj, str):
            preview = obj[:60] + ('...' if len(obj) > 60 else '')
            print(f"{indent}<str: '{preview}'>")
        else:
            print(f"{indent}<{type(obj).__name__}>")

    describe(data)
else:
    print("  zero_shot_matrice.json not found in project root.")
    