"""Fit the matched five-feature forest on the spatially separated training tiles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from ..paths import DATA


def fit(tiles, destination):
    settings = json.loads((DATA/"benchmark/model_settings.json").read_text())
    with (DATA/"benchmark/spatial_split.csv").open(encoding="utf-8-sig") as src:
        train = sorted(int(r["id"]) for r in csv.DictReader(src) if r["role"] == "train")
    assert len(train) == 174
    rng = np.random.default_rng(settings["seed"])
    digest = hashlib.sha256()
    xs, ys = [], []
    for tile in train:
        with np.load(tiles/f"{tile}.npz",allow_pickle=False) as d:
            support = d["support"]
            rgb = d["rgb"][:,support].T
            features = np.column_stack([d["sar"][support],rgb,~rgb.any(axis=1)]).astype("float32")
            labels = d["label"][support].astype(bool)
        by_class = [np.flatnonzero(~labels),np.flatnonzero(labels)]
        indices = np.concatenate([rng.choice(group,min(256,len(group)),replace=False) for group in by_class])
        xs.append(features[indices])
        ys.append(labels[indices].astype("uint8"))
        for arr in (np.array([tile],dtype="<i8"),indices.astype("<i8"),xs[-1].astype("<f4"),ys[-1]):
            digest.update(arr.tobytes())
    assert digest.hexdigest() == settings["matched_sample_sha256"]
    forest = RandomForestClassifier(**settings["forest_parameters"]).fit(np.concatenate(xs),np.concatenate(ys))
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier":forest,"columns":["sar_hh","red","green","blue","rgb_missing"],
                 "threshold":settings["probability_cutoffs"]["rf"],"operator":">",
                 "training_sample_sha256":digest.hexdigest()},destination)
    print(f"Fitted {len(forest.estimators_)} trees on {len(train)} tiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    fit(args.tiles,args.out)
