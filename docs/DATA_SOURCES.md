# Data sources, processing and access

[Project overview](../README.md) · [Reproduction guide](REPRODUCTION.md) · [中文说明](README.zh-CN.md)

The study covers Liulan Reservoir in Hengzhou, Guangxi, China. The analysis window extends from 109.22° to 109.30° E and 22.88° to 22.99° N. Times are local (UTC+8) unless marked UTC. Dates below distinguish sensor acquisition, model epoch and public release.

## Scope of the software license

The [repository MIT License](../LICENSE) covers the authors' original Python code only. It does not grant rights to datasets, derived results, figures, model weights or documentation. Follow the individual provider terms below. The repository grants no additional reuse license for materials without a separate license statement.

## Files you need to obtain separately

Only the two benchmark packages and the three original radar channels are external inputs to the full workflow. **Neither the original radar measurements nor cropped radar scenes are distributed here.** The classifiers' categorical predictions and grid-level statistics are included. All three tables and figures can be regenerated without requesting access.

| Input | Provider and route | What to request | Use in this study |
|---|---|---|---|
| Pre-event optical, event radar, binary labels | [2026 APMCM Organizing Committee, official distribution](https://www.saikr.com/vse/apmcm26) | Problem A, Dataset 1 (Gaofen-3 HH and labels) and Dataset 2 (optical). Obtain the original files through the organizer. | Training, threshold selection, calibration, evaluation and western transfer. These are distinct from the Liulan scenes. |
| Afternoon radar | [Dongguan University of Technology (东莞理工学院), Guanxingtai (莞星台) event record](https://eslab.dgut.edu.cn/posts/guang-xi-heng-zhou-liu-lan-shui-ku-fa-sheng) | Request the AIRSAT-05 X-band VV Level-2 product for Liulan, 7 July 2026, 15:01. The public event page identifies the acquisition. | Both afternoon classifier inputs, priority comparison and simulated first-day allocations. |
| Evening radar | [National Earth Observation Data Center (国家对地观测科学数据中心), NODA catalog](https://noda.ac.cn/datasharing/datasetDetails/6a4db919b4ef44591f2b5ca3) | Apply for “2026年7月7日广西南宁洪涝灾区GF3B卫星遥感影像数据集”, product 1476793. Request both GF-3B C-band HH and HV, 7 July 2026, 18:48. | HH drives evening inference. The paired HH and HV returns support a within-block comparison of digital numbers. |

The benchmark has 1,000 triplets (IDs 1001–2000). The code isolates nine eastern label grids with a scale mismatch before alignment. The matched experiment uses 174 eastern training tiles, 27 for threshold selection, 50 for calibration and 50 for assessment. Of 466 eastern tiles, 156 regular tiles have none of these four roles. All 534 western tiles form the transfer set. [File checksums](benchmark.sha256) identify the exact input versions without distributing pixel data.

### Radar product identifiers

| Channel | Original product stem | Pixel window (column, row, width, height) |
|---|---|---|
| VV | `AS05_AR_TD_004879_E109.3_N23.0_20260707150113_L2_VV_05_010` | 5540, 10594, 4172, 6127 |
| HH | `GF3B_MH1_FSII_024323_E109.6_N23.2_20260707_L2_HH_L20001476793` | 5278, 20141, 1743, 2522 |
| HV | `GF3B_MH1_FSII_024323_E109.6_N23.2_20260707_L2_HV_L20001476793` | 5278, 20141, 1743, 2522 |

Use the original georeferenced, unsigned 16-bit TIFFs. Preview images, rescaled displays and reprojected exports cannot reproduce the source measurements. [Window definitions](radar_windows.json) give zero-based offsets, affine transforms and hashes of row-major, little-endian UInt16 values. [Local import instructions](REPRODUCTION.md#restore-the-inputs) show how to verify them.

## Public inputs included in this repository

### Copernicus Sentinel-2C

**Contains modified Copernicus Sentinel data 2026.** [Copernicus product description](https://sentiwiki.copernicus.eu/web/s2-products) · [Terms](https://dataspace.copernicus.eu/terms-and-conditions) · [Earth Search scene record](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_49QCF_20260703_0_L2A)

The pre-flood baseline is Level-2A item `S2C_49QCF_20260703_0_L2A`, acquired on 3 July 2026 at 03:31:36 UTC. [Optical inputs](../data/inputs/scenes/optical/) contain local windows of B02, B03, B04 and B08 at 10 m, the 20 m scene classification layer and the source STAC record. The cloud-optimized reflectance files already account for the BOA offset. The reader applies the stored scale once. B03 and B08 support the pre-event water index.

### Evening flood evidence

Chaodong Zhou, Peng Cui and Chendi Zhang (2026), *Hydro-topographic Organization of Rapid Flood Evolution After a Reservoir Breach: Data and Processing Materials*, [Zenodo version 2](https://doi.org/10.5281/zenodo.21403922), released 17 July 2026. The source archive specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for derived data. See the [original license notice](reference-license.txt).

We extracted the 7 July evidence and valid-observation layers from `Regional_Full_Observation`, retained the native 30 m alignment and stored the local support and evidence as two bands in [evening_reference.tif](../data/spatial/evening_reference.tif). [comparison_30m.tif](../data/spatial/comparison_30m.tif) combines these observations with the four model outputs and the north–south partition. This reference shares the evening GF-3B acquisition. It measures map agreement, not independent field accuracy. Its public release followed the simulated decision on 8 July at 08:00. The later update is retrospective.

### Population and built-up surface

European Commission, Joint Research Centre (JRC), Global Human Settlement Layer, release R2023A, **2025 projection epoch**. Both layers were clipped to the broader Hengzhou area on the original WGS84 3-arcsecond grid. [JRC attribution and reuse conditions](https://human-settlement.emergency.copernicus.eu/GHSLhowToCite.php) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

- Schiavina M, Freire S, Carioli A and MacManus K (2023), [GHS-POP](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE). [Source raster](https://jrc-ghsl.s3.amazonaws.com/ghs-pop/r2023a/4326/3asec/2025/GHS_POP_E2025_GLOBE_R2023A_4326_3ss_V1_0.tif). `population.tif` measures projected residents per source cell.
- Pesaresi M and Politis P (2023), [GHS-BUILT-S](https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA). [Source tile R7 C29](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_BUILT_S_GLOBE_R2023A/GHS_BUILT_S_E2025_GLOBE_R2023A_4326_3ss/V1-0/tiles/GHS_BUILT_S_E2025_GLOBE_R2023A_4326_3ss_V1_0_R7_C29.zip). `built_surface.tif` reports square metres of built surface per source cell.

The exposure calculation weights each source cell by the fraction intersecting candidate inundation. The estimates represent modeled exposure. Actual attendance, evacuation and assistance needs were unobserved.

### Road network

[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The [road database](../data/inputs/exposure/roads.gpkg) and its adapted road network are distributed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). We selected highway ways at **2026-07-03 23:59:59 UTC**, clipped the network and built node and edge layers. [Overpass API](https://overpass-api.de/api/interpreter) query used for the snapshot:

```text
[out:json][timeout:150][date:"2026-07-03T23:59:59Z"];
way["highway"](22.73,109.15,22.99,109.43);
out body geom;
```

The road data supply geometry and access tags. Route capacity and disruption scenarios are study assumptions, not recorded road closures.

### Land cover

Zanaga D et al. (2022), [ESA WorldCover 10 m 2021 v200](https://doi.org/10.5281/zenodo.7254221). [Source tile N27E111](https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N27E111_Map.tif) · [Product information](https://esa-worldcover.org/en/data-access) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium. `western_landcover.tif` is a native-grid window used to attribute western false positives by class.

## Study-generated files

| Location | Origin and interpretation |
|---|---|
| [Benchmark records](../data/benchmark/) | Tile extents, spatial split, area estimates, masking runs, threshold sweep and class-level error totals computed for this study. |
| [Fitted models](../weights/) | Three baseline forests, the matched forest and the gated network trained on the assigned eastern tiles. Model-fitting routines are in [floodstudy/models](../floodstudy/models/). |
| [Spatial layers](../data/spatial/) | Study geometry, coverage masks, binary classifications, comparison layers and block-level summaries. The 9 m products classify candidate inundation within paired coverage. Their values do not contain the radar images. |
| [Decision data](../data/decision/) | Exposure estimates, planning zones and simulated demand and supply. [protocol.json](../data/decision/protocol.json) defines the decision time, planning assumptions and constraints. These are simulated allocations, not records of deliveries. |

Please credit the original providers when using their products. Their terms apply separately to each source. The paper authors do not grant access to provider-controlled observations.
