"""Benchmark errors, threshold search and paired split-conformal calibration."""
import json
import math
import numpy as np
import pandas as pd

from .paths import DATA


def calculate(out, base=DATA/"benchmark"):
    regional = pd.read_csv(base / "regional_predictions.csv")
    regional["absolute_error"] = (regional.predicted_km2 - regional.truth_km2).abs()
    ag = regional.groupby(["region","variant"]).agg(tiles=("id","size"), mae=("absolute_error","mean"),
        predicted_km2=("predicted_km2","sum"), reference_km2=("truth_km2","sum"))
    ag["bias_pct"] = 100*(ag.predicted_km2/ag.reference_km2-1)
    ag.to_csv(out/"regional_area_errors.csv")
    improvements = {region: 100*(1-ag.loc[(region,"matched"),"mae"]/ag.loc[(region,"baseline"),"mae"]) for region in ("east50","west534")}
    west = regional.query("region == 'west534'").pivot(index="id",columns="variant",values="absolute_error")
    improved = int((west.matched < west.baseline).sum())
    assert improved == 416
    np.testing.assert_array_equal(np.round(list(improvements.values()), 2), [7.42,15.36])
    cover = pd.read_csv(base/"landcover_errors.csv").query("model == 'M2' and scope == 'declared'")
    attribution = 100*cover.loc[cover.code.isin([10,40]),"FP_km2"].sum()/cover.FP_km2.sum()
    assert round(attribution,1) == 87.9
    baseline = pd.concat([pd.read_csv(base/f"baseline_{region}.csv").assign(region=region) for region in ("east","west")])
    baseline.query("scope == 'declared'")[["region","model","tiles","area_MAE_km2","net_area_error_km2"]].to_csv(out/"baseline_feature_sets.csv", index=False)
    search = pd.read_csv(base/"threshold_search.csv")
    settings = json.loads((DATA/"benchmark/model_settings.json").read_text())
    choices = {}
    for arm, group in search.groupby("model"):
        best = min(group.itertuples(),key=lambda r:(round(r.mae_km2,12),-round(r.balanced_iou,12),r.threshold))
        choices[arm] = best.threshold
    assert choices == settings["probability_cutoffs"]
    points = pd.read_csv(base/"masked_predictions.csv")
    points["absolute_error"] = (points.predicted_km2-points.truth_km2).abs()
    errors = points.groupby(["level","model"]).absolute_error.agg(["count","mean"])
    means = errors["mean"].unstack("model")
    assert (errors["count"] == 50).all() and list(means.index) == [0,20,40,60]
    assert ((means.rf < means.net) & (means.rf < means.ensemble)).all()
    errors.to_csv(out/"masking_point_errors.csv")
    calibration = pd.read_csv(base/"calibration_tiles.csv").query("eligible == 1")
    assessment = pd.read_csv(base/"assessment_paired.csv").query("eligible == 1")
    rows, misses = [], []
    for (level,seed), test in assessment.groupby(["level","seed"]):
        cal = calibration[(calibration.level == level) & (calibration.seed == seed)]
        assert len(cal) == 46 and len(test) == 42 and set(cal.id).isdisjoint(test.id)
        rank = math.ceil((len(cal)+1)*.90)
        for arm in ("rf","gated"):
            pred = arm + "_predicted_km2"
            q = np.sort(np.abs(cal[pred]-cal.truth_km2))[rank-1]
            lo = np.maximum(test[pred]-q, 0)
            hi = np.minimum(test[pred]+q, test.support_km2)
            covers = (lo <= test.truth_km2) & (test.truth_km2 <= hi)
            rows.append(dict(level=level, seed=seed, arm=arm, rank=rank, calibration_tiles=len(cal),
                             assessment_tiles=len(test), mae=(test[pred]-test.truth_km2).abs().mean(),
                             width_km2=(hi-lo).mean(), covered=int(covers.sum()), half_width_km2=q))
            if level == 60:
                misses.extend((arm,int(tile)) for tile in test.loc[test.truth_km2 < lo, "id"])
    intervals = pd.DataFrame(rows)
    intervals.to_csv(out/"conformal_intervals.csv",index=False)
    heavy = intervals.query("level == 60").pivot(index="seed",columns="arm",values=["mae","width_km2"])
    lower = int((heavy.mae.rf < heavy.mae.gated).sum())
    narrower = int((heavy.width_km2.gated < heavy.width_km2.rf).sum())
    repeat = pd.DataFrame(misses,columns=["arm","id"]).value_counts().unstack("arm", fill_value=0)
    repeated_ids = list(map(int,repeat[(repeat.rf == 6) & (repeat.gated == 6)].index.sort_values()))
    assert (lower,narrower) == (6,5) and repeated_ids == [1385,1434,1435,1436]
    return {"mae_reduction_pct":improvements, "western_aggregate_overestimate_pct":ag.loc[("west534","matched"),"bias_pct"],
            "western_tree_and_cropland_share_pct":attribution,"western_tiles_improved":improved,"selected_thresholds":choices,
            "lower_forest_mae_at_60pct":lower,"narrower_network_intervals_at_60pct":narrower,
            "repeated_overestimation_tile_ids":repeated_ids}
