"""ROCKET-style random convolution features (Dempster et al., 2020)."""


def sample_kernels(n_kernels, n_samples, rng):
    """Draw random length, weights, bias, dilation and padding for each kernel."""
    raise NotImplementedError("In progress")


def transform(X, kernels):
    """Return the max and the proportion of positive values for each kernel."""
    raise NotImplementedError("In progress")
