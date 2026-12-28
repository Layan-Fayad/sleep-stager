"""Made-up sleep-like signals, only for checking that the code runs correctly."""
import numpy as np

# Relative strength of each rhythm (Hz) per stage. Rough, not physiological.
RECIPES = [
    {2: 1.0, 10: 2.0, 20: 1.0},   # W
    {2: 1.2, 6: 1.6, 10: 0.7},    # N1
    {2: 2.0, 6: 1.2, 14: 1.3},    # N2
    {1: 4.5, 2: 3.5, 6: 0.8},     # N3
    {2: 1.2, 6: 1.9, 20: 0.7},    # REM
]


def simulate_people(n_people=4, epochs_per_stage=(40, 15, 90, 40, 40), sfreq=100.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(30 * sfreq)) / sfreq
    X, y, who, sd = [], [], [], []
    for p in range(n_people):
        gain = rng.uniform(0.6, 1.5, 5)      # people differ
        night = []
        for stage, n in enumerate(epochs_per_stage):
            for _ in range(n):
                sig = 3 * rng.normal(size=t.size)
                for f, a in RECIPES[stage].items():
                    wobble = np.cumsum(rng.normal(0, 0.05, t.size))
                    amp = 8 * a * gain[int(f) % 5] * rng.uniform(0.6, 1.4)
                    sig += amp * np.sin(2 * np.pi * f * t + wobble + rng.uniform(0, 6.28))
                night.append(sig)
                y.append(stage)
        X += night
        who += [f"P{p}"] * len(night)
        sd += [np.median(np.std(night, axis=1))] * len(night)
    return np.array(X), np.array(y), np.array(who), np.array(who), np.array(sd), sfreq
