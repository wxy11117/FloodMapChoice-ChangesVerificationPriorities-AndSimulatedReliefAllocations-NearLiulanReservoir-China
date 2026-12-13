"""Recompute east/west paired errors from the two five-feature forest checkpoints."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .paths import DATA,MODELS


def score(east_tiles,west_tiles,out):
    expected = pd.read_csv(DATA/"benchmark/regional_predictions.csv")
    forests = {arm:joblib.load(MODELS/f"{arm}_forest.joblib")["classifier"].set_params(n_jobs=1) for arm in ("baseline","matched")}
    results=[]
    for (region,tile),group in expected.groupby(["region","id"]):
        tiles=east_tiles if region=="east50" else west_tiles
        with np.load(tiles/f"{tile}.npz") as d:
            s=d["support"]
            rgb=d["rgb"][:,s].T
            features=np.column_stack([d["sar"][s],rgb,~rgb.any(axis=1)]).astype("float32")
            area=np.broadcast_to(d["row_km2"].reshape(-1,1),s.shape)[s]
            truth=area[d["label"][s].astype(bool)].sum()
        for row in group.itertuples():
            flooded=forests[row.variant].predict_proba(features)[:,1] > row.threshold
            predicted=area[flooded].sum()
            np.testing.assert_allclose([truth,predicted],[row.truth_km2,row.predicted_km2],rtol=0,atol=1e-9)
            results.append(dict(id=tile,region=region,variant=row.variant,threshold=row.threshold,
                                truth_km2=truth,predicted_km2=predicted))
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out,index=False)
    print(f"Verified predictions for {len(results)//2} tiles under both forests")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("east-tiles","west-tiles","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    score(a.east_tiles,a.west_tiles,a.out)
