"""Update only the common 30 m area in the retrospective simulation."""
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window, from_bounds
import shapely
from shapely.geometry import shape, Polygon
from .exposure_overlay import NativeExposure, polygon_members
from .paths import DATA


def polygonal(geom):
    if geom.geom_type in {"Polygon", "MultiPolygon"}:
        return geom
    return shapely.union_all([polygonal(p) for p in geom.geoms
        if p.geom_type in {"GeometryCollection", "Polygon", "MultiPolygon"}]) if geom.geom_type == "GeometryCollection" else Polygon()


def masks(src, cell, band=1):
    w = from_bounds(*cell.bounds, transform=src.transform)
    c, r = np.floor([w.col_off, w.row_off]).astype(int)
    x, y = np.ceil([w.col_off+w.width, w.row_off+w.height]).astype(int)
    w = Window(c, r, x-c, y-r)
    arr = src.read(band, window=w, boundless=True, fill_value=255)
    def polygonize(mask):
        pieces = [polygonal(shapely.make_valid(shape(g))) for g, _ in shapes(
            mask.astype("uint8"), mask=mask, transform=src.window_transform(w))]
        return polygonal(shapely.union_all(pieces).intersection(cell))
    return polygonize(np.isin(arr,[0,1])), polygonize(arr == 1)


def calculate(mask,out):
    grid = gpd.read_file(DATA/"spatial/planning_cells.gpkg",layer="grid")
    boundary = gpd.read_file(DATA/"spatial/study_window.geojson").to_crs(4326).geometry.iloc[0]
    source = DATA/"inputs/exposure"
    assets = NativeExposure(boundary,source/"population.tif",source/"built_surface.tif")
    rows = []
    with rasterio.open(mask) as initial, rasterio.open(DATA/"spatial/comparison_30m.tif") as paired:
        for row in grid.itertuples():
            cell = row.geometry
            common, later = masks(paired,cell,band=2)
            first_valid, first_pos = masks(initial,cell)
            updated = first_pos.difference(common).union(later.intersection(first_valid))
            unknown = cell.difference(first_valid)
            def population(region):
                members = list(polygon_members(shapely.make_valid(region)))
                return assets.sum(np.asarray(members,dtype=object))[0]
            rows.append(dict(grid_id=row.grid_id,scenario="paired_update",
                             pop_positive=population(updated),pop_unknown=population(unknown)))
    result = pd.DataFrame(rows).sort_values("grid_id")
    expected = pd.read_csv(DATA/"decision/reference_exposure.csv").query("scenario == 'paired_update'").sort_values("grid_id")
    for key in ["pop_positive","pop_unknown"]:
        np.testing.assert_allclose(result[key],expected[key],rtol=1e-8,atol=1e-6)
    result.to_csv(out/"reference_exposure.csv",index=False)
