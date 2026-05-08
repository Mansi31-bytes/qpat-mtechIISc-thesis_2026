# probe_preprocessing.py
import patato as pat
print("patato version:", pat.__version__)
print("\nAttributes/classes in patato:")
for x in dir(pat):
    if not x.startswith("_"):
        print(f"  {x}")
print("\nSubmodules:")
import patato.recon
for x in dir(patato.recon):
    if not x.startswith("_"):
        print(f"  recon.{x}")

# Check for known preprocessing classes
try:
    from patato.recon import RawDataProcessor
    print("\nRawDataProcessor available")
except ImportError:
    print("\nNo RawDataProcessor")

try:
    from patato.processing import DefaultMSOTPreProcessor
    print("DefaultMSOTPreProcessor available")
except ImportError:
    print("No DefaultMSOTPreProcessor in patato.processing")

try:
    from patato.recon.preproc import DefaultMSOTPreProcessor
    print("DefaultMSOTPreProcessor available in recon.preproc")
except ImportError:
    print("No DefaultMSOTPreProcessor in recon.preproc")