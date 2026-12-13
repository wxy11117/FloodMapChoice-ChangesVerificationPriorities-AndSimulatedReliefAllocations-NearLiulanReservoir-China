"""Nearest-neighbour alignment to reference tiles and ellipsoidal cell areas."""
import numpy as np
from pyproj import Geod
from rasterio.warp import reproject, Resampling
from scipy.ndimage import binary_propagation

GEOD = Geod(ellps="WGS84")
def align(array, source, grid):
    dest = np.zeros(grid.shape, dtype=array.dtype)
    reproject(array, dest, src_transform=source.transform, src_crs=source.crs,
              dst_transform=grid.transform, dst_crs=grid.crs,
              resampling=Resampling.nearest)
    return dest


def joint_edge_fill(black_opt, radar, optical_coverage, sar_valid):
    """Return bool pixels linked to a tile edge by four-neighbour contact.

    All inputs share the label grid. Eligible pixels have all-zero optical RGB,
    raw SAR intensity 255, optical coverage, and SAR validity. This diagnostic
    does not change either input's declared validity or the label values.
    """
    eligible = (np.asarray(black_opt, dtype=bool) & (radar == 255)
                & np.asarray(optical_coverage, dtype=bool) & np.asarray(sar_valid, dtype=bool))
    seed = np.zeros_like(eligible)
    seed[[0, -1], :] = eligible[[0, -1], :]
    seed[:, [0, -1]] = eligible[:, [0, -1]]
    return binary_propagation(seed, mask=eligible)

def area_by_row(ds):
    """Area of one label-grid cell per row in square kilometres."""
    if ds.crs.to_epsg() != 4326 or ds.transform.b or ds.transform.d:
        raise ValueError("Expected north-up WGS84 label grid")
    dx, dy = ds.res
    lon, top = ds.bounds.left, ds.bounds.top
    north = top - np.arange(ds.height) * dy
    return np.array([abs(GEOD.polygon_area_perimeter(
        [lon, lon + dx, lon + dx, lon], [lat, lat, lat - dy, lat - dy]
    )[0]) / 1e6 for lat in north])
