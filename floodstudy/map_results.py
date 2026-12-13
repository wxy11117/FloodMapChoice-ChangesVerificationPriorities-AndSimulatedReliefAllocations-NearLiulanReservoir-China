"""Recalculate native areas, map agreement and regional disagreement."""
import json
import numpy as np
import pandas as pd
import rasterio

from .grid_overlap import EPS, read_candidate
from .paths import DATA


def calculate(out, maps=None, echoes_csv=None):
    spatial = DATA / "spatial"
    maps = spatial if maps is None else maps
    cuts = json.loads((DATA / "benchmark/model_settings.json").read_text())["grade_cutoffs"]
    names = ("General", "Relatively Strong", "Strong", "Extremely Strong")
    rows, comparisons = [], []
    with rasterio.open(spatial / "evening_reference.tif") as ref, rasterio.open(spatial / "comparison_30m.tif") as archive:
        observed, reference = ref.read()
        north = archive.read(1) == 1
        for scene in ("AIRSAT", "GF3B"):
            for arm in ("net", "rf"):
                path = maps / f"candidate_{scene.lower()}_{arm}.tif"
                with rasterio.open(path) as src:
                    mask = src.read(1, masked=True)
                    total = mask.count()
                    count = int((mask == 1).sum())
                valid, positive = read_candidate(path, "candidate", ref)
                use = (observed == 1) & np.isin(reference, [0, 1]) & (valid >= 720 - EPS)
                flagged = positive >= 0.5 * valid - EPS
                band = archive.read(archive.descriptions.index(f"{scene}_{arm}") + 1)
                np.testing.assert_array_equal(use, band != 255)
                np.testing.assert_array_equal(flagged[use], band[use] == 1)
                np.testing.assert_array_equal(reference[use], archive.read(2)[use])
                for zone, selected in (("all", use), ("north", use & north), ("south", use & ~north)):
                    model_only = np.count_nonzero(selected & flagged & (reference == 0))
                    ref_only = np.count_nonzero(selected & ~flagged & (reference == 1))
                    both = np.count_nonzero(selected & flagged & (reference == 1))
                    iou = both / (both + model_only + ref_only)
                    comparisons.append(dict(scene=scene, model=arm, zone=zone, cells=int(selected.sum()),
                                            candidate_only=model_only, reference_only=ref_only, both=both,
                                            xor_cells=model_only + ref_only, iou=iou))
                    if zone == "all":
                        fraction = count / total
                        rows.append(dict(scene=scene, classifier=arm, paired_cells=int(total),
                                         candidate_pixels=count, area_km2=count*0.000081, fraction_pct=100*fraction,
                                         grade=names[np.searchsorted(cuts, fraction, side="left")], iou_30m=iou))
    table = pd.DataFrame(rows)
    exact = pd.read_csv(spatial / "native_counts.csv").set_index(["scene","model"])
    np.testing.assert_array_equal(table.candidate_pixels,
                                  [exact.loc[(r.scene,r.classifier),"positive_9m_pixels"] for r in table.itertuples()])
    comp = pd.DataFrame(comparisons).set_index(["scene","model","zone"]).sort_index()
    ref_counts = pd.read_csv(spatial / "overlap_counts.csv").set_index(comp.index.names).sort_index()
    np.testing.assert_array_equal(comp[["cells","both","candidate_only","reference_only"]],
                                  ref_counts[["cells","both","candidate_only","reference_only"]])
    table.to_csv(out/"table_1_flood_maps.csv", index=False)
    changes = comp.xor_cells.unstack("model")
    differences = (changes.rf-changes.net).unstack("zone")[["north","south","all"]]
    np.testing.assert_array_equal(differences.loc[["AIRSAT","GF3B"]], [[-796,424,-372],[-730,461,-269]])
    comp.to_csv(out/"regional_disagreement.csv")
    echoes = pd.read_csv(echoes_csv or spatial/"backscatter.csv").query("hemisphere == 'south' and target == 'GF3B_reference_only' and target_n >= 10 and control_n >= 10")
    echoes = echoes.dropna(subset=["HH_target_median_DN","HH_control_median_DN","HV_target_median_DN","HV_control_median_DN"]).copy()
    darker = (echoes.HH_target_median_DN < echoes.HH_control_median_DN) & (echoes.HV_target_median_DN < echoes.HV_control_median_DN)
    echoes.assign(darker_in_both=darker).to_csv(out/"southern_backscatter.csv", index=False)
    assert len(echoes) == darker.sum() == 36
    return {"paired_9m_pixels": int(table.paired_cells.iloc[0]), "common_30m_cells":int(comp.loc[("AIRSAT","rf","all"),"cells"]),
            "southern_blocks_darker_in_both": int(darker.sum())}
