"""Rank positive exposure densities on the shared 1 km calibration grid."""
import json
import numpy as np
import pandas as pd
from .paths import DATA

THRESHOLD_FILE = DATA / "benchmark/model_settings.json"
METRICS = ("pop", "built", "road")
WEIGHTS = {"equal": (1/3, 1/3, 1/3), "pop": (0.6, 0.2, 0.2)}
MIN_COVERAGE = 0.5


def _coverage(df):
    if df.grid_id.duplicated().any() or df.grid_id.isna().any():
        raise ValueError("Each grid needs a unique nonmissing identifier.")
    if (df.aoi_m2 <= 0).any() or (df.common_m2 < 0).any():
        raise ValueError("Invalid grid area.")
    coverage = df.common_m2 / df.aoi_m2
    if (coverage > 1 + 1e-8).any():
        raise ValueError("Common area exceeds grid area.")
    return coverage.clip(upper=1)


def _density(df, metric, scenario):
    field = f"road_{scenario}_m" if metric == "road" else f"{metric}_{scenario}"
    if (df[field] < 0).any():
        raise ValueError(f"Negative exposure in {field}")
    return df[field].div(df.common_m2.where(df.common_m2 > 0)).mul(1e6)


def fit_reference(df_1km):
    """Fit once on the 1 km raw table. The returned dict can be saved as JSON."""
    calibration = df_1km.loc[_coverage(df_1km) >= MIN_COVERAGE]
    thresholds = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))["grade_cutoffs"]
    reference = {"min_coverage": MIN_COVERAGE, "hazard_thresholds": thresholds,
                 "calibration_grids": len(calibration), "positive_density": {}}
    for metric in METRICS:
        values = pd.concat([_density(calibration, metric, s) for s in ("model", "ref")])
        reference["positive_density"][metric] = sorted(values[values.gt(0)].tolist())
    return reference


def _level(values, positive, thresholds):
    output = pd.Series(pd.NA, index=values.index, dtype="Int64")
    valid = values.notna()
    output.loc[valid & ~positive] = 0
    selected = valid & positive
    output.loc[selected] = 1 + np.searchsorted(thresholds, values[selected], side="left")
    return output


def score_grid(df, reference):
    """Return four rows per grid. Percentiles and fractions have range [0,1]."""
    coverage = _coverage(df)
    results = []
    for scenario in ("model", "ref"):
        area = df[f"{scenario}_new_m2"]
        hazard = area.div(df.common_m2.where(df.common_m2.gt(0))).where(coverage.notna())
        if (hazard < 0).any() or (hazard > 1 + 1e-8).any():
            raise ValueError("Invalid new-water area fraction.")
        hazard = hazard.clip(upper=1)
        base = pd.DataFrame({"grid_id": df.grid_id, "scenario": scenario,
                             "coverage_frac": coverage, "low_coverage": coverage.lt(reference["min_coverage"]),
                             "hazard_frac": hazard})
        base["hazard_level"] = _level(hazard, hazard.gt(0), reference["hazard_thresholds"])
        positive = pd.Series(False, index=df.index)
        for metric in METRICS:
            density = _density(df, metric, scenario).where(coverage.notna())
            positive |= density.gt(0)
            percentile = pd.Series(np.nan, index=df.index)
            percentile.loc[density.eq(0)] = 0
            sample = reference["positive_density"][metric]
            if sample:
                mask = density.gt(0)
                percentile.loc[mask] = np.searchsorted(sample, density[mask], side="right") / len(sample)
            base[f"{metric}_pctile"] = percentile
        for name, weights in WEIGHTS.items():
            result = base.copy()
            result["weight"] = name
            score = sum(base[f"{m}_pctile"] * w for m, w in zip(METRICS, weights))
            result["exposure_score"] = score
            result["exposure_level"] = _level(score, positive, [0.25, 0.50, 0.75])
            product = result.hazard_level * result.exposure_level
            result["priority_level"] = _level(product, product.gt(0).fillna(False), [3, 8])
            results.append(result)
    return pd.concat(results, ignore_index=True)
