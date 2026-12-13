"""Train and verify the 5-, 8- and 16-feature comparison forests."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..baseline_variants import VARIANTS, features
from ..paths import DATA, MODELS


def verify_trees(model, checkpoint):
    saved = joblib.load(checkpoint)["classifier"]
    assert len(model.estimators_) == len(saved.estimators_)
    for a,b in zip(model.estimators_,saved.estimators_):
        for attr in ("feature","threshold","children_left","children_right","value"):
            np.testing.assert_array_equal(getattr(a.tree_,attr),getattr(b.tree_,attr))


def fit(tiles, out):
    settings = json.loads((DATA/"benchmark/model_settings.json").read_text())
    train = settings["baseline_training"]
    east = pd.read_csv(DATA/"benchmark/tile_index.csv").query(
        "grid_status == 'regular' and label_west > 114").set_index("id").sort_index()
    tile_width = (east.label_east-east.label_west).max()
    left = east.loc[settings["baseline_holdout"],"label_west"].min()
    eligible = east.index[east.label_east <= left-tile_width]
    rng = np.random.default_rng(settings["seed"])
    assert sorted(rng.choice(eligible,80,replace=False)) == train
    digest = hashlib.sha256()
    x, y = [], []
    for tile in train:
        with np.load(tiles/f"{tile}.npz") as d:
            values = features(d)
            labels = d["label"][d["declared_support"]].astype(bool)
        groups = [np.flatnonzero(~labels),np.flatnonzero(labels)]
        ix = np.concatenate([rng.choice(group,min(len(group),256),replace=False) for group in groups])
        x.append(values[ix])
        y.append(labels[ix].astype("uint8"))
        for arr in (np.asarray([tile],dtype="<i8"),ix.astype("<i8"),x[-1].astype("<f4"),y[-1]):
            digest.update(arr.tobytes())
    assert digest.hexdigest() == "fa227915fcd5e221aadc7c8c3c3302d57c2f16c03d916786bd044978c43f2b4c"
    out.mkdir(parents=True,exist_ok=True)
    for filename,columns in VARIANTS.values():
        classifier = RandomForestClassifier(**settings["forest_parameters"])
        classifier.fit(np.concatenate(x)[:,columns],np.concatenate(y))
        path = MODELS/(filename+".joblib")
        verify_trees(classifier,path)
        attributes = joblib.load(path)
        attributes["classifier"] = classifier
        joblib.dump(attributes,out/path.name,compress=3)
        print(f"Verified {filename} on the original training split")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args()
    fit(a.tiles,a.out)
