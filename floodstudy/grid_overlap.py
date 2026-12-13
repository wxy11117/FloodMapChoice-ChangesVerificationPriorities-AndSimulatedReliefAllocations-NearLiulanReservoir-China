"""Exact overlaps between north-up 9 m candidates and 30 m reference cells."""
import numpy as np
import rasterio
from scipy.sparse import csr_matrix

EPS = 1e-7
AREA = 900.
def axis_weights(src_start, src_step, src_n, dst_start, dst_step, dst_n):
    """Intersection lengths in metres; coordinates increase in index direction."""
    s = src_start + src_step * np.arange(src_n)
    d = dst_start + dst_step * np.arange(dst_n)
    length = np.minimum(d[:, None] + dst_step, s + src_step) - np.maximum(d[:, None], s)
    return csr_matrix(length.clip(min=0))


def read_candidate(path, kind, reference):
    with rasterio.open(path) as src:
        assert src.crs == reference.crs and src.count == 1 and src.nodata == 255
        t, r = src.transform, reference.transform
        assert (t.a, t.e, t.b, t.d, r.a, r.e, r.b, r.d) == (9,-9,0,0,30,-30,0,0)
        grid = src.read(1, masked=True)
        good = ~np.ma.getmaskarray(grid)
        assert set(np.unique(grid.data[good])) <= ({0,1,2,3} if kind == "transition" else {0,1})
        yes = good & (grid.data == (2 if kind == "transition" else 1))
        wx = axis_weights(t.c, 9, src.width, r.c, 30, reference.width)
        wy = axis_weights(-t.f, 9, src.height, -r.f, 30, reference.height)
        def integrate(mask):
            return (wx @ (wy @ mask.astype(float)).T).T
        valid_area, yes_area = integrate(good), integrate(yes)
        # The cropped reference rectangle encloses the entire candidate rectangle.
        assert abs(valid_area.sum() - 81 * good.sum()) < 0.01
        assert abs(yes_area.sum() - 81 * yes.sum()) < 0.01
        assert np.all(yes_area <= valid_area + EPS) and valid_area.max() <= AREA + EPS
        # Independently integrate a reproducible sample of coastal/cloud-edge
        # and interior cells with rectangular intersections in map coordinates.
        rng = np.random.default_rng(20260707)
        for sample in [(valid_area > EPS) & (valid_area < AREA - EPS), valid_area >= AREA - EPS]:
            indices = np.flatnonzero(sample)
            for idx in rng.choice(indices, min(20, indices.size), replace=False):
                row, col = np.unravel_index(idx, valid_area.shape)
                x, top = r * (int(col), int(row))
                v = p = 0.0
                c0 = int(np.floor((x - t.c) / 9))
                r0 = int(np.floor((t.f - top) / 9))
                for i in range(max(0,r0), min(src.height,r0+5)):
                    for j in range(max(0,c0), min(src.width,c0+5)):
                        sx, sy = t * (j, i)
                        w = max(0, min(sx+9,x+30)-max(sx,x))
                        h = max(0, min(sy,top)-max(sy-9,top-30))
                        v += w*h*good[i,j]
                        p += w*h*yes[i,j]
                assert abs(v-valid_area[row,col]) < EPS and abs(p-yes_area[row,col]) < EPS
        return valid_area, yes_area
