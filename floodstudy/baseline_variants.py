"""Rebuild the three baseline feature sets and the western land-cover attribution."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.vrt import WarpedVRT
from scipy.ndimage import uniform_filter

from .paths import DATA, MODELS

VARIANTS = {"M1":("baseline_forest",list(range(5))),
            "M2":("optical_forest",[0,1,2,3,4,13,14,15]),
            "M3":("texture_forest",list(range(16)))}


def features(d):
    valid = d["declared_support"]
    radar = d["sar"]
    r, g, b = d["rgb"][:,valid].astype(np.float32)
    missing = (r == 0) & (g == 0) & (b == 0)
    channels = [radar[valid],r,g,b,missing]
    colors = [(g-r)/np.maximum(g+r,1), (b-r)/np.maximum(b+r,1),
              (g+b)/np.maximum(r+g+b,1), (r+g+b)/3]
    channels.extend(np.where(missing,-999,v) for v in colors)
    support = d["sar_valid"]
    signal = radar.astype(float)*support
    for size in (3,7):
        count = uniform_filter(support.astype(float),size=size,mode="constant")
        den = np.where(count>1e-8,count,1.)
        mean = uniform_filter(signal,size=size,mode="constant")/den
        moment = uniform_filter(signal**2,size=size,mode="constant")/den
        sd = np.sqrt(np.maximum(0.,moment-mean**2))
        for values in (mean,sd):
            channels.append(np.where(support,values,-999)[valid])
    extra = d["optical_band4"][valid].astype("float32")
    contrasts = [extra,(g-extra)/np.maximum(g+extra,1),(extra-b)/np.maximum(extra+b,1)]
    channels.extend(np.where(missing,-999,v) for v in contrasts)
    return np.column_stack(channels).astype("float32")


def baseline_scores(tiles,out):
    base = DATA/"benchmark"
    settings = json.loads((base/"model_settings.json").read_text())
    packs = {name: joblib.load(MODELS/(file+".joblib")) for name,(file,_) in VARIANTS.items()}
    out.mkdir(parents=True,exist_ok=True)
    for pack in packs.values():
        pack["classifier"].set_params(n_jobs=1)
    with rasterio.open(DATA/"inputs/exposure/western_landcover.tif") as wc:
        for region,ids in (("east",settings["baseline_holdout"]),("west",range(1467,2001))):
            rows = []
            by_class = {arm:np.zeros(256) for arm in packs}
            for tile in ids:
                with np.load(tiles/f"{tile}.npz") as d:
                    s = d["declared_support"]
                    x = features(d)
                    y = d["label"][s].astype(bool)
                    area = np.broadcast_to(d["row_km2"][:,None],s.shape)[s]
                    if region=="west":
                        with WarpedVRT(wc,crs="EPSG:4326",transform=Affine(*d["transform"]),
                                       height=s.shape[0],width=s.shape[1],nodata=0) as vrt:
                            land = vrt.read(1)[s]
                for arm,pack in packs.items():
                    columns = VARIANTS[arm][1]
                    pred = pack["classifier"].predict_proba(x[:,columns])[:,1] > pack["threshold"]
                    fp = pred & ~y
                    delta = area[fp].sum()-area[y & ~pred].sum()
                    rows.append(dict(id=tile,model=arm,area_error=abs(delta),bias=delta))
                    if region=="west":
                        by_class[arm] += np.bincount(land[fp],weights=area[fp],minlength=256)
            frame = pd.DataFrame(rows)
            frame.to_csv(out/f"baseline_{region}_tiles.csv",index=False)
            summary = frame.groupby("model").agg(tiles=("id","size"),area_MAE_km2=("area_error","mean"),
                                                  net_area_error_km2=("bias","sum")).reset_index()
            summary["scope"] = "declared"
            expected = pd.read_csv(base/f"baseline_{region}.csv").query("scope == 'declared'").sort_values("model")
            np.testing.assert_allclose(summary.area_MAE_km2,expected.area_MAE_km2,atol=1e-10,rtol=0)
            summary.to_csv(out/f"baseline_{region}.csv",index=False)
    landcover = pd.read_csv(base/"landcover_errors.csv").query("scope == 'declared'").copy()
    measured = [by_class[r.model][r.code] for r in landcover.itertuples()]
    np.testing.assert_allclose(measured,landcover.FP_km2,rtol=1e-10,atol=1e-9)
    landcover["FP_km2"] = measured
    landcover.to_csv(out/"landcover_errors.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    baseline_scores(args.tiles,args.out)
