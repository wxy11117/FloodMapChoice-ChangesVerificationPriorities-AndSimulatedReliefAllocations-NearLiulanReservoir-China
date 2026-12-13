"""Recalculate afternoon exposure in the 117 planning cells from external GHSL and roads."""
import argparse
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from .exposure_overlay import NativeExposure, mask_parts, CRS
from .paths import DATA


def measure(population,built,roads,maps,destination):
    spatial = DATA/"spatial"
    cells = gpd.read_file(spatial/"planning_cells.gpkg",layer="grid").set_index("grid_id").sort_index()
    groups = pd.read_csv(spatial/"grid_zones.csv").set_index("grid_id")
    geom = gpd.read_file(spatial/"study_window.geojson").to_crs(4326).geometry.iloc[0]
    asset = NativeExposure(geom,population,built)
    edges = gpd.read_file(roads,layer="network_edges").to_crs(CRS).geometry.to_numpy()
    tree = shapely.STRtree(edges)
    def summary(polygons):
        population, surface = asset.sum(polygons)
        pieces, lines = tree.query(polygons,predicate="intersects")
        length = shapely.length(shapely.intersection(polygons[pieces],edges[lines])).sum()
        return np.array([shapely.area(polygons).sum()/1e6,population,surface,length/1000])

    rows = []
    initial = []
    for arm, name in (("net","gated"),("rf","M1matched")):
        with rasterio.open(maps/f"candidate_airsat_{arm}.tif") as src:
            for grid_id, cell in cells.geometry.items():
                support, fragments = mask_parts(src,cell)
                area, pop, area_built, length = summary(fragments)
                if arm == "net":
                    east,north = grid_id.split("_")
                    row = dict(grid_id=grid_id,e_min=int(east[1:]),n_min=int(north[1:]))
                    total = summary(np.array([cell],dtype=object))
                    observed = summary(support)
                    values = {"total":total,"observed":observed,"candidate":(area,pop,area_built,length),
                              "unknown":np.maximum(total-observed,0)}
                    for group,metrics in values.items():
                        row[f"area_{group}_km2"],row[f"pop_{group}"],row[f"built_{group}_m2"],row[f"road_{group}_km"] = metrics
                    initial.append(row)
                rows.append(dict(method=name,grid_id=grid_id,zone_id=groups.at[grid_id,"zone_id"],
                                 area_candidate_km2=area,pop_candidate=pop,
                                 built_candidate_m2=area_built,road_candidate_km=length))
    measured = pd.DataFrame(rows)
    expected = pd.read_csv(DATA/"decision/grid_exposure.csv")
    keys = ["method","grid_id","zone_id"]
    np.testing.assert_allclose(measured.set_index(keys).sort_index(),expected.set_index(keys).sort_index(),rtol=1e-8,atol=1e-6)
    destination.parent.mkdir(parents=True,exist_ok=True)
    raw = pd.DataFrame(initial).set_index("grid_id").sort_index()
    control = pd.read_csv(DATA/"decision/initial_grid.csv").set_index("grid_id").loc[raw.index,raw.columns]
    np.testing.assert_allclose(raw,control,rtol=1e-8,atol=1e-6)
    raw.to_csv(destination.parent/"initial_grid.csv")
    measured.to_csv(destination,index=False)
    print(f"Verified {len(measured)} grid/model records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("population","built","roads","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--maps",type=Path,default=DATA/"spatial")
    a = parser.parse_args()
    measure(a.population,a.built,a.roads,a.maps,a.out)
