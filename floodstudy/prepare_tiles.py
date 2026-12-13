"""Align optical, radar and label rasters to each native benchmark label grid."""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from .benchmark_alignment import align, area_by_row, joint_edge_fill
from .paths import DATA


def index_files(root, stem):
    matches = {}
    pattern = re.compile(re.escape(stem) + r"(\d+)\.tiff?$",re.IGNORECASE)
    for path in Path(root).rglob("*"):
        m = pattern.fullmatch(path.name)
        if m:
            tile = int(m[1])
            if tile in matches:
                raise ValueError(f"Ambiguous input for {stem}{tile} in {root}")
            matches[tile] = path
    if not matches:
        raise FileNotFoundError(f"No files matching {stem}<id>.tif in {root}")
    return matches


def prepare(optical, radar, labels, destination, selected=()):
    optical = index_files(optical, "before_s2_")
    radar = index_files(radar, "after_gf3_hh_")
    labels = index_files(labels, "label_")
    index = pd.read_csv(DATA/"benchmark/tile_index.csv").query("grid_status == 'regular'").set_index("id")
    ids = sorted(selected or index.index)
    destination.mkdir(parents=True,exist_ok=True)
    for tile in ids:
        with rasterio.open(labels[tile]) as ref, rasterio.open(radar[tile]) as src, rasterio.open(optical[tile]) as opt:
            rgb = np.stack([align(channel,opt,ref) for channel in opt.read((1,2,3))])
            sar = align(src.read(1),src,ref)
            coverage = align(np.ones(opt.shape,dtype=np.uint8),opt,ref)>0
            declared = align(src.read_masks(1),src,ref)>0
            black = ~rgb.any(axis=0)
            edge = joint_edge_fill(black,sar,coverage,declared)
            assert int(edge.sum()) == index.at[tile,"joint_edge_fill_suspect_pixels"]
            valid = declared & ~edge
            label_valid = ref.read_masks(1)>0
            arrays = dict(rgb=rgb,sar=sar,label=ref.read(1),optical_valid=coverage & ~black,
                          sar_valid=valid,support=valid & label_valid,row_km2=area_by_row(ref),
                          declared_support=declared & label_valid,
                          optical_band4=align(opt.read(4),opt,ref),
                          transform=np.asarray(tuple(ref.transform)[:6]))
        tmp = destination/f"{tile}.tmp.npz"
        np.savez_compressed(tmp,**arrays)
        tmp.replace(destination/f"{tile}.npz")
    print(f"Prepared {len(ids)} tiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("optical","radar","labels","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--ids",nargs="+",type=int,help="Optional list of regular tile IDs")
    args = parser.parse_args()
    prepare(args.optical,args.radar,args.labels,args.out,args.ids)
