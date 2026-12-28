"""Summarise the recordings in data/ and plot band power by sleep stage."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sleepstager.bandpower import BANDS, relative_bandpower
from sleepstager.data import STAGES, find_pairs, load_night, subject_id


def main(folder="data"):
    pairs = find_pairs(folder)
    if not pairs:
        sys.exit(f"No PSG/Hypnogram pairs in {folder}/. See the README for the download.")
    features, labels = [], []
    for psg, hyp in pairs:
        X, y, sfreq = load_night(psg, hyp)
        counts = np.bincount(y, minlength=len(STAGES))
        print(subject_id(psg), psg.name, dict(zip(STAGES, counts.tolist())))
        features.append(relative_bandpower(X, sfreq))
        labels.append(y)
    F, y = np.concatenate(features), np.concatenate(labels)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(BANDS))
    present = [s for s in range(len(STAGES)) if (y == s).any()]
    for k, s in enumerate(present):
        ax.bar(x + (k - (len(present) - 1) / 2) * 0.16, F[y == s].mean(axis=0), 0.15, label=STAGES[s])
    ax.set_xticks(x, BANDS)
    ax.set_ylabel("Mean relative power")
    ax.set_title("Band power by sleep stage")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("bandpower_by_stage.png", dpi=150)
    print("Saved bandpower_by_stage.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
