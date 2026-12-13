"""Rebuild original-mask scores and six paired placements from the aligned tile arrays."""
import json

import numpy as np
import pandas as pd

from .paths import DATA
from .score_benchmark import score


def grade_thresholds(tiles):
    meta = pd.read_csv(DATA/"benchmark/spatial_split.csv")
    fractions = []
    for tile in meta.loc[meta.role.eq("train"),"id"]:
        with np.load(tiles/f"{tile}.npz") as sample:
            valid = sample["support"]
            area = sample["row_km2"]
            support = valid.sum(axis=1) @ area
            if support < .95 * area.sum() * valid.shape[1]:
                continue
            flooded = (valid & (sample["label"] == 1)).sum(axis=1) @ area
            if flooded > 0:
                fractions.append(float(flooded/support))
    assert len(fractions) == 165
    return np.quantile(fractions, [.25,.5,.75], method="linear")


def compare(actual, expected, keys, columns):
    left = actual.set_index(keys,verify_integrity=True).sort_index()
    right = expected.set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index,right.index)
    np.testing.assert_allclose(left[columns],right[columns],atol=1e-9,rtol=0)


def paired_estimates(tiles,output,interpreter):
    base = DATA/"benchmark"
    settings = json.loads((base/"model_settings.json").read_text())
    cuts = grade_thresholds(tiles)
    np.testing.assert_allclose(cuts,settings["grade_cutoffs"],rtol=0,atol=1e-12)
    output.mkdir(parents=True,exist_ok=True)
    seed = settings["seed"]
    score(tiles,"selection",seed,output,interpreter)
    search = pd.read_csv(output/f"selection_{seed}_threshold_search.csv")
    compare(search,pd.read_csv(base/"threshold_search.csv"),["model","threshold"],["mae_km2","balanced_iou"])
    search.to_csv(output/"threshold_search.csv",index=False)
    split = pd.read_csv(base/"spatial_split.csv").set_index("id")
    for role, filename in (("assessment","assessment_paired.csv"),("calibration","calibration_tiles.csv")):
        runs = []
        for placement in range(seed,seed+6):
            print(f"Scoring {role} at mask seed {placement}",flush=True)
            score(tiles,role,placement,output,interpreter)
            raw = pd.read_csv(output/f"{role}_{placement}_areas.csv")
            if role == "assessment" and placement == seed:
                compare(raw,pd.read_csv(base/"masked_predictions.csv"),["id","level","model"],
                        ["truth_km2","predicted_km2","eligible","threshold"])
                raw.to_csv(output/"masked_predictions.csv",index=False)
            observations = raw[raw.level.gt(0) & raw.model.isin(["rf","net"])]
            result = observations.pivot(index=["id","seed","level","eligible","support_km2","full_km2","truth_km2"],
                                        columns="model", values="predicted_km2")
            result = result.rename(columns={"net":"gated_predicted_km2","rf":"rf_predicted_km2"}).reset_index()
            result["block"] = result.id.map(split.block)
            runs.append(result)
        measured = pd.concat(runs,ignore_index=True)
        expected = pd.read_csv(base/filename)
        compare(measured,expected,["id","seed","level"],
                ["eligible","truth_km2","rf_predicted_km2","gated_predicted_km2","support_km2"])
        measured.to_csv(output/filename,index=False)
