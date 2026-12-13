"""Reproducible edge occlusion, measured over originally visible scoring pixels."""
import numpy as np


def optical_mask(optical_valid, support, tile_id, fraction, seed=20261126):
    valid = np.asarray(optical_valid, dtype=bool)
    domain = valid & np.asarray(support, dtype=bool)
    if not 0 <= fraction <= 1 or valid.ndim != 2 or valid.shape != np.shape(support):
        raise ValueError("Expected matching 2-D masks and a fraction in [0,1]")
    count = round(float(fraction) * int(domain.sum()))
    if count == 0:
        return valid.copy()
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(tile_id)]))
    # A scan from a randomly chosen edge produces nested strips with at most
    # one partial terminal row/column and masks context outside scored support.
    rank = np.arange(valid.size, dtype=np.int32).reshape(valid.shape)
    if rng.integers(2):
        rank = np.arange(valid.size, dtype=np.int32).reshape(valid.shape[::-1]).T
    if rng.integers(2):
        rank = rank[::-1]
    if rng.integers(2):
        rank = rank[:, ::-1]
    end = np.partition(rank[domain], count - 1)[count - 1]
    return valid & (rank > end)
