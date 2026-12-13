"""Compare raw evening HH and HV digital numbers in matched 1 km blocks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

from .paths import DATA
from .radar_aggregation import aggregate


def measure(hh_file,hv_file,out):
    with rasterio.open(DATA/"spatial/comparison_30m.tif") as ref:
        hh, hh_valid, _, _ = aggregate(hh_file, ref)
        hv, hv_valid, _, _ = aggregate(hv_file, ref)
        north, label, afternoon = ref.read([1,2,3])
        r,c = np.indices(ref.shape)
        x,y = ref.transform*(c+.5,r+.5)
    valid = (north != 255) & (label <= 1) & (afternoon <= 1)
    valid &= (hh_valid >= .8) & (hv_valid >= .8) & (hh > 0) & (hv > 0)
    valid &= np.isfinite(hh) & np.isfinite(hv)
    e = (np.floor(x/1000)*1000).astype(int)
    n = (np.floor(y/1000)*1000).astype(int)
    rows = []
    for half,flag,case in (("south",0,"GF3B_reference_only"),("north",1,"AIRSAT_only")):
        region = valid & (north == flag)
        for east,northing in np.unique(np.column_stack([e[region],n[region]]),axis=0):
            cell = region & (e == east) & (n == northing)
            target = cell & ((label == 1) & (afternoon == 0) if flag == 0 else (label == 0) & (afternoon == 1))
            controls = cell & (label == 0) & (afternoon == 0)
            row = dict(hemisphere=half,target=case,grid_id=f"E{east}_N{northing}",target_n=int(target.sum()),control_n=int(controls.sum()))
            for pol, band in (("HH",hh),("HV",hv)):
                for category,mask in (("target",target),("control",controls)):
                    row[f"{pol}_{category}_median_DN"] = float(np.median(band[mask].astype(np.float64))) if mask.any() else np.nan
            rows.append(row)
    measured = pd.DataFrame(rows)
    expected = pd.read_csv(DATA/"spatial/backscatter.csv")
    keys = ["grid_id","hemisphere","target"]
    checked = expected.set_index(keys).sort_index()
    actual = measured.set_index(keys).sort_index().reindex(columns=checked.columns)
    pd.testing.assert_index_equal(actual.index,checked.index)
    np.testing.assert_allclose(actual,checked,atol=1e-6,rtol=1e-7,equal_nan=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    measured.to_csv(out,index=False)
    print(f"Verified {len(measured)} block/region records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("hh","hv","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a = parser.parse_args()
    measure(a.hh,a.hv,a.out)
