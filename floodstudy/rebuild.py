"""Regenerate analysis inputs from the packaged imagery, fitted models and geodata."""
from .paths import DATA


def benchmark(work, network_python):
    from .prepare_tiles import prepare
    from .score_regions import score
    from .baseline_variants import baseline_scores
    from .rebuild_benchmark import paired_estimates

    raw = DATA/"inputs/benchmark"
    tiles = work/"tiles"
    output = work/"benchmark"
    print("Aligning regular benchmark tiles",flush=True)
    prepare(raw/"optical",raw/"radar",raw/"labels",tiles)
    print("Scoring the baseline variants and WorldCover attribution",flush=True)
    baseline_scores(tiles,output)
    score(tiles,tiles,output/"regional_predictions.csv")
    paired_estimates(tiles,output,network_python)
    return output


def study_area(work, network_python):
    from .prepare_acquisitions import run
    from .map_scenes import classify
    from .measure_backscatter import measure as backscatter
    import numpy as np
    import rasterio

    sensors = DATA/"inputs/scenes"
    scenes = work/"aligned_scenes"
    maps = work/"maps"
    print("Preparing optical and radar inputs",flush=True)
    count = run(sensors/"optical",sensors/"afternoon_vv.tif",sensors/"evening_hh.tif",scenes)
    assert count == 724449
    classify(scenes,maps,network_python)
    for path in maps.glob("candidate_*.tif"):
        with rasterio.open(path) as candidate, rasterio.open(DATA/"spatial"/path.name) as expected:
            assert candidate.transform == expected.transform and candidate.crs == expected.crs
            np.testing.assert_array_equal(candidate.read(1),expected.read(1))
    echoes = work/"backscatter.csv"
    backscatter(sensors/"evening_hh.tif",sensors/"evening_hv.tif",echoes)
    return maps,echoes,exposure_analysis(work,maps)


def exposure_analysis(work, maps):
    """Measure exposure and route access using either archived or fresh masks."""
    from .measure_exposure import measure as exposure
    from . import road_access, reference_update
    decisions = work/"decision"
    assets = DATA/"inputs/exposure"
    exposure(assets/"population.tif",assets/"built_surface.tif",assets/"roads.gpkg",maps,decisions/"grid_exposure.csv")
    first = maps/"candidate_airsat_net.tif"
    road_access.calculate(first,decisions)
    reference_update.calculate(first,decisions)
    return decisions
