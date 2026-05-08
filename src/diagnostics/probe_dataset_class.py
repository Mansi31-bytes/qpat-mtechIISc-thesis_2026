# probe_dataset_class.py
# Check what stats the paper computes for normalization
import sys
sys.path.insert(0, r"E:\Mansi mtech New\26.4.26  phantom scans\paper_repo")

from utils.data_loading import PalpaitineDataset
import inspect

# Show full source of the dataset class
print(inspect.getsource(PalpaitineDataset))