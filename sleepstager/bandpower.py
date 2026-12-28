"""Band-power features: the baseline the random-convolution model has to beat."""
import numpy as np
from scipy.signal import welch

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 16),
    "beta": (16, 30),
}


def relative_bandpower(X, sfreq):
    """(epochs, samples) -> (epochs, bands). Each row sums to 1."""
    freqs, psd = welch(X, fs=sfreq, nperseg=int(4 * sfreq), axis=-1)
    power = np.stack(
        [psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) for lo, hi in BANDS.values()],
        axis=1,
    )
    return power / power.sum(axis=1, keepdims=True)


def amplitude(X, night):
    """One number per epoch: how big the waves are, on a log scale.

    Band power only sees shares, so it misses that N3 waves are large and REM
    waves are small. Each night is compared with its own typical epoch, because
    headsets and people differ in overall signal size.
    """
    size = np.log10(X.std(axis=1) + 1e-12)
    for n in np.unique(night):
        size[night == n] -= np.median(size[night == n])
    return size[:, None]
