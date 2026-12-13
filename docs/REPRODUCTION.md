# Reproducing the analysis

[Project overview](../README.md) · [Data sources](DATA_SOURCES.md) · [Example outputs](../examples/)

## Public workflow

Use a short checkout path, such as `liulan`. Run these commands in the project root with Python 3.12 and assertions enabled. Use a clean virtual environment. The first check uses only Python's standard library.

```bash
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all
```

The default run recomputes Tables 1–3 and the underlying diagnostics, solves the integer programs and renders Figures 1–3. No account, API key, GPU or network connection is needed after installation. Outputs go to `results/`. Use `--out` to keep runs separate.

| Command | Computation |
|---|---|
| `python reproduce.py verify` | Check the SHA-256 hashes of the files in the public release against [the manifest](../MANIFEST.sha256). |
| `python reproduce.py tables` | Recalculate error and coverage statistics, 9 m area fractions, 30 m intersections, priorities, demand, plans and service levels. |
| `python reproduce.py figures` | Draw all figures as PNG, PDF and SVG from the archived figure inputs. On Windows add `--emf` for EMFs with outlined lettering. |
| `python reproduce.py geodata --out results/geodata` | Rebuild exposure and road access from the distributed layers, recalculate both decision comparisons, and regenerate the tables and figures. |
| `python reproduce.py scenes --out results/scenes` | With the three radar channels restored, infer all four maps from the optical and radar inputs, measure HH/HV contrasts and run the downstream workflow. This uses archived benchmark predictions. |
| `python reproduce.py rebuild --out results/rebuilt` | With both radar and benchmark files restored, also realign the benchmark tiles and rescore the trained models. Refitting is a separate step. |

### What to compare

- [Table 1](../examples/table_1_flood_maps.csv) reports 9 m candidate areas over 724,449 paired pixels. The percentages use the same denominator for each scene and classifier. IoU uses 61,639 shared 30 m cells.
- [Table 2](../examples/table_2_zone_allocations.csv) reports the afternoon model substitution with all 181 packs open. Half the sum of absolute quota changes gives the number reassigned.
- [Table 3](../examples/table_3_minimum_fulfillment.csv) evaluates each fixed allocation against both sets of estimated demand. Entries are percentages. Compare after rounding to two decimals.
- [Decision scenarios](../examples/decision_scenarios.csv) distinguishes the afternoon model change from the later reference update. [Summary](../examples/summary.json) contains the remaining numerical checks.

The matched assessment uses the same training partition and four masking levels. The selected cutoffs are 0.78 for the matched forest, 0.56 for the network and 0.65 for the equal-weight average. The matched forest checkpoint retains an earlier 0.79 cutoff. The matched comparison reads [model_settings.json](../data/benchmark/model_settings.json) and uses strict exceedance. The six mask identifiers are integer seeds.

At 60% additional masking, the forest has lower mean absolute area error at all six placements. The network has narrower conformal intervals at five. The 36 southern blocks for the dual-polarization comparison require at least ten cells in each class. The separate priority analysis selects 36 southern cells by a 50% coverage rule.

## Restore the inputs

Obtain the original files using the [provider guide](DATA_SOURCES.md). Unpack them outside the repository. The commands below assume sibling directories `inputs/airsat`, `inputs/gf3b`, `inputs/dataset1` and `inputs/dataset2`. Replace these arguments with your own paths. The importer reads local files recursively, checks the product or file identities, and writes only to ignored directories.

```bash
python -m pip install -r requirements-models.txt
python restore_inputs.py --radar ../inputs/airsat ../inputs/gf3b
python reproduce.py scenes --out results/scenes
```

The three source products must retain the stems listed in [radar_windows.json](radar_windows.json). The importer extracts the exact native windows without resampling. To reproduce the benchmark as well, run the following after the radar import.

```bash
python restore_inputs.py --benchmark ../inputs/dataset1 ../inputs/dataset2
python reproduce.py rebuild --out results/rebuilt
```

The original benchmark filenames are matched case-insensitively. The importer checks all 3,000 file digests and normalizes local names to `before_s2_<id>.tif`, `after_gf3_hh_<id>.tif` and `label_<id>.tif`. Do not commit the restored inputs. The public release excludes the two benchmark packages and both radar acquisitions.

## Refit the models

After `rebuild`, the aligned arrays are in `results/rebuilt/intermediate/tiles`. To produce just those arrays after importing the benchmark, run:

```bash
python -m floodstudy.prepare_tiles --optical data/inputs/benchmark/optical --radar data/inputs/benchmark/radar --labels data/inputs/benchmark/labels --out results/rebuilt/intermediate/tiles
```

Then train the models into a separate directory.

```bash
python -m floodstudy.models.fit_baselines --tiles results/rebuilt/intermediate/tiles --out results/refit
python -m floodstudy.models.fit_forest --tiles results/rebuilt/intermediate/tiles --out results/refit/matched_forest.joblib
python -m floodstudy.models.fit_network --tiles results/rebuilt/intermediate/tiles --out results/refit
```

The replay reads the study checkpoints in `weights/`. The fit commands leave these files unchanged. Only load model files from a trusted source.

The study used Python 3.12 and PyTorch 2.5.1 with CUDA 12.4 for network training and benchmark inference. The scene inference path uses the CPU. For a separate PyTorch environment pass `--network-python` followed by the Python executable when invoking `scenes` or `rebuild`. Training and inference on different hardware can change scores near the cutoffs. Numerical checks stop the workflow if reconstruction does not match the archived arrays or comparison tolerances.

## Code map

| Topic | Entry points in `floodstudy/` | Main outputs |
|---|---|---|
| Benchmark and uncertainty | `prepare_tiles.py`, `baseline_variants.py`, `score_regions.py`, `rebuild_benchmark.py`, `benchmark_results.py` | `regional_area_errors.csv`, `masking_point_errors.csv`, `conformal_intervals.csv` |
| Inundation and map comparison | `prepare_acquisitions.py`, `map_scenes.py`, `map_results.py`, `measure_backscatter.py` | Table 1, `regional_disagreement.csv`, `southern_backscatter.csv` |
| Verification priority and relief | `measure_exposure.py`, `road_access.py`, `reference_update.py`, `demand.py`, `quota_solver.py`, `decision_results.py` | Tables 2–3, `verification_priorities.csv`, `decision_scenarios.csv` |
| Figures | `plots/study_area.py`, `plots/spatial_agreement.py`, `plots/zone_allocation.py` | Figures 1–3 in `results/` |
