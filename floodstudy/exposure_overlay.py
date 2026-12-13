"""Grid/footprint overlay using native population cells and road segments."""
import math
import numpy as np
import rasterio
import shapely as sh
from pyproj import Transformer
from rasterio.features import shapes
from rasterio.windows import Window, from_bounds
from shapely.geometry import shape

CRS = 32649
def window_for(src, bounds):
    win = from_bounds(*bounds, transform=src.transform)
    c,r = max(0, math.floor(win.col_off)), max(0, math.floor(win.row_off))
    return Window(c,r,min(src.width, math.ceil(win.col_off+win.width))-c,
                  min(src.height, math.ceil(win.row_off+win.height))-r)


def polygon_members(geom):
    if geom.geom_type == 'Polygon':
        if geom.area:
            yield geom
    elif geom.geom_type in ('GeometryCollection','MultiPolygon'):
        for part in geom.geoms:
            yield from polygon_members(part)


def mask_parts(src, cell):
    win = window_for(src,cell.bounds)
    data = src.read(1,window=win)
    parts = []
    for keep in (data!=255, data==1):
        pieces = []
        for geom,_ in shapes(keep.astype('uint8'), mask=keep, transform=src.window_transform(win)):
            cut = sh.make_valid(shape(geom)).intersection(cell)
            pieces.extend(polygon_members(cut))
        parts.append(np.array(pieces,dtype=object))
    return parts


class NativeExposure:
    def __init__(self, boundary, population, built_up):
        with rasterio.open(population) as pop, rasterio.open(built_up) as built:
            assert np.allclose(pop.transform, built.transform, atol=1e-11, rtol=0) and pop.crs == built.crs and pop.shape == built.shape
            assert pop.crs.to_epsg() == 4326
            window = window_for(pop, boundary.bounds)
            t = pop.window_transform(window)
            arrays = [s.read(1, window=window, masked=True) for s in (pop,built)]
            r,c = np.indices(arrays[0].shape)
            r,c = r.ravel(), c.ravel()
            x = t.c + t.a*(c[:,None]+[0,1,1,0])
            y = t.f + t.e*(r[:,None]+[0,0,1,1])
            x,y = Transformer.from_crs(4326, CRS, always_xy=True).transform(x,y)
            cells = sh.polygons(np.stack((x,y),axis=-1))
            good = np.array([(~np.ma.getmaskarray(a) & (a.data>=0) & np.isfinite(a.data)).ravel() for a in arrays])
            self.good = good
            self.density = np.array([a.filled(0).ravel() for a in arrays]) / sh.area(cells)
            self.cells = cells
            self.tree = sh.STRtree(cells)

    def sum(self, polygons):
        ii,jj = self.tree.query(polygons,predicate='intersects')
        areas = sh.area(sh.intersection(polygons[ii], self.cells[jj]))
        assert not np.any((areas>1e-6) & ~self.good[:,jj]), 'Missing GHSL coverage'
        return self.density[:,jj] @ areas
