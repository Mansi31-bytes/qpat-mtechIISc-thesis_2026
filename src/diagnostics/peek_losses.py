# peek_losses.py
# Quickly shows the contents of fold_0/losses.csv so we know its format.
# Run from project root:  python peek_losses.py

from pathlib import Path
ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
csv_path = ROOT / "path_c_weights_v2" / "fold_0" / "losses.csv"
print(f"File: {csv_path}")
print(f"Size: {csv_path.stat().st_size} bytes")
print()
print("Contents (first 20 lines):")
print("-" * 60)
with open(csv_path, "r") as f:
    for i, line in enumerate(f):
        print(f"{i+1:3d} | {line.rstrip()}")
        if i >= 19:
            print("    | (truncated)")
            break