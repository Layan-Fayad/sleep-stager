"""Simulated problems of a low-cost EEG headset, at severity 0 (none) to 4.

Sizes are relative to the typical amplitude of the whole night, so quiet stages
such as REM suffer more than deep sleep, as they would with a real noise floor.
Mains hum is left out: Sleep-EDF is sampled at 100 Hz, so 60 Hz cannot appear.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

SEVERITIES = (0, 1, 2, 3, 4)
SIZE = {
    "noise": (0, 0.25, 0.5, 1.0, 2.0),     # broadband sensor noise, x night SD
    "muscle": (0, 0.25, 0.5, 1.0, 2.0),    # 20-45 Hz muscle-like noise, x night SD
    "drift": (0, 1.0, 2.0, 4.0, 8.0),      # slow 0.05-0.5 Hz sway, x night SD
    "dropout": (0, 0.1, 0.2, 0.4, 0.6),    # fraction of the epoch lost
}
PROBLEMS = tuple(SIZE)


def corrupt(X, sfreq, problem, severity, night_sd, rng):
    """Return a damaged copy of X. night_sd is one value per epoch."""
    X = np.array(X, dtype=np.float64)
    size = SIZE[problem][severity]
    if size == 0:
        return X
    n_epochs, n = X.shape
    scale = size * np.asarray(night_sd, dtype=float).reshape(-1, 1)

    if problem == "noise":
        return X + scale * rng.normal(size=X.shape)

    if problem == "muscle":
        sos = butter(4, (20, 45), btype="bandpass", fs=sfreq, output="sos")
        burst = sosfiltfilt(sos, rng.normal(size=X.shape), axis=1)
        return X + scale * burst / burst.std(axis=1, keepdims=True)

    if problem == "drift":
        t = np.arange(n) / sfreq
        freq = rng.uniform(0.05, 0.5, (n_epochs, 1))
        phase = rng.uniform(0, 2 * np.pi, (n_epochs, 1))
        return X + scale * np.sqrt(2) * np.sin(2 * np.pi * freq * t + phase)

    if problem == "dropout":
        block = int(sfreq)                       # one-second gaps
        n_blocks = n // block
        lost = int(round(size * n_blocks))
        for e in range(n_epochs):
            for b in rng.choice(n_blocks, lost, replace=False):
                X[e, b * block:(b + 1) * block] = 0
        return X

    raise ValueError(f"Unknown problem: {problem}")


def corrupt_at_random(X, sfreq, night_sd, rng):
    """Give every epoch one random problem at severity 1-4, for training."""
    out = np.empty(X.shape)
    problem = rng.integers(len(PROBLEMS), size=len(X))
    severity = rng.integers(1, len(SEVERITIES), size=len(X))
    for p, name in enumerate(PROBLEMS):
        for s in SEVERITIES[1:]:
            pick = (problem == p) & (severity == s)
            if pick.any():
                out[pick] = corrupt(X[pick], sfreq, name, s, np.asarray(night_sd)[pick], rng)
    return out
