# Flood-map choice changes verification priorities and simulated relief allocations near Liulan Reservoir, China

[Release v1.0.0](https://github.com/wxy11117/FloodMapChoice-ChangesVerificationPriorities-AndSimulatedReliefAllocations-NearLiulanReservoir-China/releases/tag/v1.0.0) · [MIT for code](LICENSE) · [Data sources and access](docs/DATA_SOURCES.md) · [Reproduction guide](docs/REPRODUCTION.md) · [Example outputs](examples/) · [中文说明](docs/README.zh-CN.md)

How much can the choice of a flood classifier change a relief plan when the satellite image, supply and road scenarios stay the same? This repository compares a gated U-Net and a matched random forest near Liulan Reservoir in Hengzhou, Guangxi, China. It includes the analysis code, five fitted models, public geospatial layers and derived results.

On the 15:01 radar acquisition of 7 July 2026, switching to the forest raised the candidate inundation fraction from **3.09% to 4.77%**. Verification priority rose in **29 of 36** eligible southern cells. With the full stock available, the simulated plan redirected **51 of 181 packs** across nine zones.

![Nine planning zones showing the change in modeled quotas when the afternoon classifier changes, with increases and decreases totaling 51 packs each](examples/figure_3_zone_allocation.png)

*Figure 3. The two panels show the same 51 reassigned packs by location and by size of the change. The allocations describe a planning simulation.*

## Run with public data

The public checkout reproduces **all three tables and three figures** from tile-level estimates, classification masks and exposure data. No application for satellite imagery is needed for this workflow.

```bash
git clone --branch v1.0.0 --depth 1 https://github.com/wxy11117/FloodMapChoice-ChangesVerificationPriorities-AndSimulatedReliefAllocations-NearLiulanReservoir-China.git liulan
cd liulan
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all
```

Use Python 3.12. The program writes CSV tables, a JSON summary and PNG, PDF and SVG figures to `results/`. On Windows, `python reproduce.py all --emf` also exports EMF files.

For a deeper check, run `python reproduce.py geodata --out results/geodata`. It recomputes exposure and road access from the distributed map layers and solves the allocation problems again.

## Find the evidence

| Research question | Table or record | Figure |
|---|---|---|
| Where were the observations available and how did the classifiers perform on the benchmark? | [Evaluation summary](examples/summary.json) | [1 · Study area and timeline](examples/figure_1_study_area.png) |
| How do inundation estimates and spatial agreement vary by classifier and radar pass? | [1 · Candidate areas, grades and IoU](examples/table_1_flood_maps.csv) | [2 · Agreement at 30 m](examples/figure_2_spatial_agreement.png) |
| Which zones gain or lose packs when the classifier changes? | [2 · Full-day quotas](examples/table_2_zone_allocations.csv) | [3 · Spatial allocation and net changes](examples/figure_3_zone_allocation.png) |
| How well does each fixed plan perform under both demand estimates? | [3 · Minimum zone fulfillment](examples/table_3_minimum_fulfillment.csv) | [Scenario comparisons](examples/decision_scenarios.csv) |

Two comparisons use different information. Replacing the classifier on the same afternoon image reassigns 51 of 181 packs, or 25 of the 45 reserve packs after the first 136 are committed. Updating the plan with a reference released on 17 July reassigns 33 of 181 or 31 of 45, respectively. The latter is a retrospective exercise.

## Data provenance

| Source | Included here | Original access |
|---|---|---|
| [2026 APMCM Organizing Committee, Problem A](https://www.saikr.com/vse/apmcm26) | Split assignments, area estimates, diagnostics and source checksums | Obtain the two benchmark packages from the organizer. |
| [Copernicus Sentinel-2C](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_49QCF_20260703_0_L2A) | Optical bands and scene classification, 3 July | Contains modified Copernicus Sentinel data 2026. |
| [Dongguan University of Technology, Guanxingtai](https://eslab.dgut.edu.cn/posts/guang-xi-heng-zhou-liu-lan-shui-ku-fa-sheng) | Afternoon AIRSAT-05 predictions and coverage masks | Request the VV image from the provider. |
| [National Earth Observation Data Center](https://noda.ac.cn/datasharing/datasetDetails/6a4db919b4ef44591f2b5ca3) | Evening GF-3B predictions and block-level HH/HV summaries | Apply for product 1476793. |
| [Zhou, Cui and Zhang, Zenodo v2](https://doi.org/10.5281/zenodo.21403922) | Derived evening reference and valid coverage | [CC BY 4.0](docs/reference-license.txt). The reference shares the evening acquisition. |
| [JRC GHS-POP](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE) and [GHS-BUILT-S](https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA) | Local population and built-up grids | R2023A, 2025 epoch. |
| [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) | Road graph and ways, 3 July 2026 | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). |
| [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) | Western land-cover window | [CC BY 4.0](https://esa-worldcover.org/en/data-access). |

**Original radar images and benchmark triplets are excluded.** To rerun image inference or training, first see [product identifiers, applications, attribution and licenses](docs/DATA_SOURCES.md). Then use the [local import and rebuilding instructions](docs/REPRODUCTION.md#restore-the-inputs). The study's demand assumptions, road capacities and supply levels are documented in the [simulation protocol](data/decision/protocol.json).

## License and reuse

The [MIT License](LICENSE) applies only to the original Python source code in [floodstudy/](floodstudy/), [reproduce.py](reproduce.py) and [restore_inputs.py](restore_inputs.py). Retain the copyright and permission notices when redistributing the code.

The code license excludes datasets, derived tables, figures, model weights and documentation. For source-specific terms and attribution, see [Data sources and access](docs/DATA_SOURCES.md). The [reference dataset notice](docs/reference-license.txt) applies to the upstream archive described there. Third-party software retains its own licenses.
