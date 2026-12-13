"""Score paired optical masks and recompute threshold curves from tile probabilities."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from .models.optical_mask import optical_mask
from .paths import DATA,MODELS,ROOT

LEVELS = (0,20,40,60)
GRID = np.arange(101,dtype=float)/100


def curve(prob,y,area):
    bins = np.searchsorted(GRID,prob.astype(np.float64),side="left")
    def predicted(weights):
        totals = np.bincount(bins,weights=weights,minlength=len(GRID)+1)
        return np.cumsum(totals[:0:-1])[::-1]
    tp, fp = predicted(area*y), predicted(area*~y)
    truth = area[y].sum()
    return np.stack([abs(tp+fp-truth), tp, fp, truth-tp, area[~y].sum()-fp])


def score(tiles,role,seed,out,interpreter,selected=None):
    index = pd.read_csv(DATA/"benchmark/spatial_split.csv")
    ids = sorted(index.loc[index.role.eq(role),"id"])
    if selected:
        if set(selected)-set(ids):
            raise ValueError("Some selected tiles do not belong to this split")
        ids = sorted(set(selected))
    cut = json.loads((DATA/"benchmark/model_settings.json").read_text())["probability_cutoffs"]
    forest = joblib.load(MODELS/"matched_forest.joblib")["classifier"].set_params(n_jobs=1)
    stats = {arm:np.zeros((4,5,len(GRID))) for arm in cut} if role=="selection" else {}
    rows = []
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([str(interpreter),"-B","-m","floodstudy.models.tile_network","--tiles",str(tiles.resolve()),
                        "--out",tmp,"--seed",str(seed),"--ids",*map(str,ids)],cwd=ROOT,check=True)
        for tile in ids:
            net = np.load(Path(tmp)/f"{tile}.npy")
            with np.load(tiles/f"{tile}.npz") as d:
                valid = d["support"]
                area = np.broadcast_to(d["row_km2"][:,None],valid.shape)[valid]
                full = d["row_km2"].sum()*valid.shape[1]
                truth = d["label"][valid].astype(bool)
                visible = d["optical_valid"]
                rgb = d["rgb"][:,valid].T
                radar = d["sar"][valid]
                for i,level in enumerate(LEVELS):
                    keep = optical_mask(visible,valid,tile,level/100,seed)
                    masked = rgb.copy()
                    masked[~keep[valid]] = 0
                    features = np.column_stack([radar,masked,~masked.any(axis=1)]).astype("float32")
                    rf = forest.predict_proba(features)[:,1]
                    scores = {"rf":rf,"net":net[i].astype(np.float64),"ensemble":(rf+net[i].astype(np.float64))/2}
                    for arm,prob in scores.items():
                        if role == "selection":
                            stats[arm][i] += curve(prob,truth,area)
                        rows.append(dict(id=tile,level=level,seed=seed,model=arm,eligible=int(area.sum()>=.95*full),
                                         support_km2=area.sum(),full_km2=full,threshold=cut[arm],
                                         truth_km2=area[truth].sum(),predicted_km2=area[prob>cut[arm]].sum()))
    stem = f"{role}_{seed}"
    pd.DataFrame(rows).to_csv(out/f"{stem}_areas.csv",index=False)
    if stats:
        threshold_rows = []
        for arm, levels in stats.items():
            err,tp,fp,fn,tn = levels.mean(axis=0)
            fg = np.divide(tp,tp+fp+fn,out=np.zeros_like(tp),where=(tp+fp+fn)>0)
            bg = np.divide(tn,tn+fp+fn,out=np.zeros_like(tn),where=(tn+fp+fn)>0)
            for k,t in enumerate(GRID):
                threshold_rows.append(dict(model=arm,threshold=t,mae_km2=err[k]/len(ids),balanced_iou=(fg[k]+bg[k])/2))
        pd.DataFrame(threshold_rows).to_csv(out/f"{stem}_threshold_search.csv",index=False)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("selection","calibration","assessment"),required=True)
    parser.add_argument("--seed",type=int,default=20261126)
    parser.add_argument("--ids",nargs="+",type=int)
    parser.add_argument("--tiles",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--network-python",default=sys.executable)
    a=parser.parse_args()
    score(a.tiles,a.role,a.seed,a.out,a.network_python,a.ids)
