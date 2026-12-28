"""ROCKET-style random convolution features (Dempster et al., 2020).

Each kernel is a short random pattern. We slide it along the signal and keep two
numbers: its best match (max) and how often it matched above a threshold (the
proportion of positive values). The kernels are never trained.
"""
import numpy as np
from numba import njit, prange

LENGTHS = (7, 9, 11)


def sample_kernels(n_kernels, n_samples, rng):
    """Draw random length, weights, bias, dilation and padding for each kernel."""
    kernels = []
    for _ in range(n_kernels):
        length = int(rng.choice(LENGTHS))
        weights = rng.normal(size=length)
        weights -= weights.mean()
        # Dilation spreads the pattern out, so kernels cover fast and slow rhythms.
        max_exponent = np.log2((n_samples - 1) / (length - 1))
        dilation = int(2 ** rng.uniform(0, max_exponent))
        padding = ((length - 1) * dilation) // 2 if rng.random() < 0.5 else 0
        kernels.append((weights.astype(np.float32), float(rng.uniform(-1, 1)), dilation, padding))
    return kernels


@njit(parallel=True, fastmath=True, cache=True)
def _apply(X, weights, bias, dilation, padding):
    n_epochs, n = X.shape
    length = weights.size
    n_out = n + 2 * padding - (length - 1) * dilation
    out = np.empty((n_epochs, 2), dtype=np.float32)
    for e in prange(n_epochs):
        acc = np.full(n_out, np.float32(bias), dtype=np.float32)
        x = X[e]
        for j in range(length):
            shift = j * dilation - padding
            lo = max(0, -shift)
            hi = min(n_out, n - shift)
            w = weights[j]
            for i in range(lo, hi):
                acc[i] += w * x[i + shift]
        best = acc[0]
        positive = 0
        for i in range(n_out):
            if acc[i] > best:
                best = acc[i]
            if acc[i] > 0:
                positive += 1
        out[e, 0] = best
        out[e, 1] = positive / n_out
    return out


def transform(X, kernels):
    """(epochs, samples) -> (epochs, 2 * kernels): max and proportion positive."""
    X = np.asarray(X, dtype=np.float32)
    # Each epoch is z-scored, so features describe shape and not amplitude.
    sd = X.std(axis=1, keepdims=True)
    X = (X - X.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1)
    return np.concatenate([_apply(X, *k) for k in kernels], axis=1)
