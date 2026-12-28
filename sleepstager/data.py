"""Load Sleep-EDF recordings and cut them into labelled 30-second epochs."""
from pathlib import Path

import mne
import numpy as np

EPOCH_SECONDS = 30
CHANNEL = "EEG Fpz-Cz"
STAGES = ["W", "N1", "N2", "N3", "REM"]

# Sleep-EDF uses the older R&K scoring. Stages 3 and 4 are merged into N3.
# Unscored ("?") and movement epochs are not listed here, so they are dropped.
LABELS = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def subject_id(path):
    """SC4001E0-PSG.edf -> 'SC00'. Both nights of a person share one id."""
    name = Path(path).name
    return name[:2] + name[3:5]


def find_pairs(folder):
    """Match each PSG file with the hypnogram from the same night."""
    folder = Path(folder)
    pairs = []
    for psg in sorted(folder.rglob("*-PSG.edf")):
        match = sorted(psg.parent.glob(psg.name[:7] + "*-Hypnogram.edf"))
        if match:
            pairs.append((psg, match[0]))
    return pairs


def epochs_from_raw(raw, wake_margin_minutes=30):
    """Return (X, y, sfreq): X is (epochs, samples) in microvolts, y is stage index."""
    sfreq = raw.info["sfreq"]
    size = int(round(EPOCH_SECONDS * sfreq))
    signal = raw.get_data(picks=[CHANNEL])[0] * 1e6

    X, y, starts = [], [], []
    for ann in raw.annotations:
        label = LABELS.get(ann["description"])
        if label is None:
            continue
        onset = ann["onset"] - raw.first_time
        for i in range(int(ann["duration"] // EPOCH_SECONDS)):
            t = onset + i * EPOCH_SECONDS
            a = int(round(t * sfreq))
            if a >= 0 and a + size <= signal.size:
                X.append(signal[a:a + size])
                y.append(label)
                starts.append(t)
    if not X:
        raise ValueError("No scored epochs found in this recording.")
    X, y, starts = np.array(X), np.array(y), np.array(starts)

    # Recordings run about 20 hours, mostly awake. Keep a margin around sleep.
    asleep = starts[y > 0]
    if asleep.size:
        margin = wake_margin_minutes * 60
        keep = (starts >= asleep[0] - margin) & (starts <= asleep[-1] + margin)
        X, y = X[keep], y[keep]
    return X, y, sfreq


def load_night(psg_path, hypnogram_path):
    raw = mne.io.read_raw_edf(psg_path, include=[CHANNEL], preload=True, verbose="error")
    raw.set_annotations(mne.read_annotations(hypnogram_path), emit_warning=False)
    return epochs_from_raw(raw)
