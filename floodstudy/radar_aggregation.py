"""Aggregate a georeferenced SAR intensity product to the study grid."""
import math
import numpy as np
import rasterio as rio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, intersection

NODATA = -9999.
def source_window(src, ref):
    """Bound the densified target edges in source pixel coordinates with a halo."""
    xs = np.linspace(ref.bounds.left, ref.bounds.right, 81)
    ys = np.linspace(ref.bounds.bottom, ref.bounds.top, 81)
    x = np.r_[xs, xs, np.full_like(ys, xs[0]), np.full_like(ys, xs[-1])]
    y = np.r_[np.full_like(xs, ys[0]), np.full_like(xs, ys[-1]), ys, ys]
    sx, sy = Transformer.from_crs(ref.crs, src.crs, always_xy=True).transform(x, y)
    col, row = (~src.transform) * (sx, sy)
    if not np.isfinite(col).all() or not np.isfinite(row).all():
        raise ValueError("Nonfinite source window. Check the source CRS and affine transform.")
    l, r = math.floor(col.min()) - 4, math.ceil(col.max()) + 4
    t, b = math.floor(row.min()) - 4, math.ceil(row.max()) + 4
    return Window(l, t, r - l, b - t)


def aggregate(path, ref):
    with rio.open(path) as src:
        if not src.crs or src.transform == Affine.identity():
            raise ValueError(f"{path.name}: missing CRS or affine georeferencing; inspect XML, GCP and RPC geometry before overlay.")
        if src.count != 1 or np.dtype(src.dtypes[0]).kind not in "iuf":
            raise ValueError(f"{path.name}: expected one real-valued SAR band; confirm product encoding.")
        win = source_window(src, ref)
        meta = dict(name=path.name, band_count=src.count, width=src.width, height=src.height,
                    crs=src.crs.to_string(), transform=list(src.transform)[:6], bounds=list(src.bounds),
                    pixel_spacing_crs_units=list(src.res), dtype=src.dtypes[0],
                    nodata=str(src.nodata), scales=list(src.scales), offsets=list(src.offsets))
        dest_shape = (ref.height, ref.width)
        try:
            actual = intersection(win, Window(0, 0, src.width, src.height))
        except rio.errors.WindowError:
            return (np.full(dest_shape,NODATA,np.float32), np.zeros(dest_shape,np.float32),
                    np.zeros(dest_shape,np.float32), meta)
        window_shape = (int(win.height),int(win.width))
        # A zero-padded bounding window represents areas outside the source footprint.
        if math.prod(window_shape) > 70_000_000:
            raise ValueError("Unusually large source window. Check source spacing and sensor georeferencing.")
        target_y = int(actual.row_off - win.row_off)
        target_x = int(actual.col_off - win.col_off)
        sl = np.s_[target_y:target_y + int(actual.height), target_x:target_x + int(actual.width)]
        samples = src.read(1, window=actual, masked=True)
        values = samples.data
        good = (~np.ma.getmaskarray(samples)) & np.isfinite(values) & (values > 0)
        buf = np.zeros(window_shape, np.float32)
        src_aff = src.window_transform(win)
        def average():
            dest = np.zeros(dest_shape, np.float32)
            reproject(buf, dest, src_transform=src_aff, src_crs=src.crs,
                      dst_transform=ref.transform, dst_crs=ref.crs,
                      src_nodata=None, dst_nodata=None, resampling=Resampling.average)
            return dest
        buf[sl] = 1
        footprint = np.clip(average(), 0, 1)
        buf[sl] = good
        coverage = np.clip(average(), 0, 1)
        buf[sl] = np.where(good, values, 0)
        total = average()
        mean = np.divide(total, coverage, out=np.full(dest_shape, NODATA, np.float32),
                         where=coverage>0)
        assert np.all(coverage <= footprint + 1e-5)
        return mean, coverage, footprint, meta
