"""Local SAR grey levels on non-overlapping 256-pixel tiles of the ~9 m grid."""
import numpy as np


def sar_relative(sar, sar_valid):
    """Scale one tile, including a partial edge tile. Only finite valid SAR contributes."""
    sar = np.asarray(sar)
    mask = np.asarray(sar_valid)
    if sar.ndim != 2 or mask.shape != sar.shape or not all(0 < s <= 256 for s in sar.shape):
        raise ValueError("SAR and its validity mask must be matching 2-D tiles of 1..256 pixels per axis")
    valid = mask.astype(bool) & np.isfinite(sar)
    values = sar[valid].astype(np.float64)
    output = np.zeros(sar.shape, dtype=np.float32)
    meta = {"n": int(values.size), "lo": None, "hi": None}
    if values.size:
        lo, hi = np.percentile(values, [2, 98], method="linear")
        meta.update(lo=float(lo), hi=float(hi))
        if hi == lo:
            output[valid] = 0.5
        else:
            output[valid] = (np.clip(values, lo, hi) - lo) / (hi - lo)
    return output, meta
