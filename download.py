"""Download Sleep-EDF nights from PhysioNet into data/. About 50 MB per night.

python download.py 3     first 3 people, both nights
python download.py 20    first 20 people
"""
import sys
from pathlib import Path

from mne.datasets.sleep_physionet.age import fetch_data

n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
folder = Path(__file__).parent / "data"
files = fetch_data(subjects=list(range(n)), recording=(1, 2), path=str(folder), on_missing="warn")
print(f"{len(files)} nights ready in {folder}")
