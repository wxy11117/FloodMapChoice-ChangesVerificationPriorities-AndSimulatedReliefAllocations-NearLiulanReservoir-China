# 六蓝水库洪水制图、核查优先级与模拟物资分配

[英文首页](../README.md) · [固定版本 v1.0.0](https://github.com/wxy11117/FloodMapChoice-ChangesVerificationPriorities-AndSimulatedReliefAllocations-NearLiulanReservoir-China/releases/tag/v1.0.0) · [逐项数据来源与申请入口](DATA_SOURCES.md) · [完整运行说明](REPRODUCTION.md) · [示例结果](../examples/)

本研究固定同一景卫星观测，比较门控 U-Net 与匹配随机森林给出的候选新增淹没范围，分析模型选择怎样影响现场核查优先级和九区物资配额。研究区位于广西横州市六蓝水库近区。所有物资分配均为情景模拟。

## 直接复现

在项目根目录使用 Python 3.12 运行以下命令。完成依赖安装后，公开版可离线复算三张表并绘制三幅图。

```bash
python reproduce.py verify
python -m pip install -r requirements.txt
python reproduce.py all
```

结果写入 `results/`。如需从候选淹没图、人口、建成面和道路图层重新计算暴露量、道路可达性与分配方案，运行 `python reproduce.py geodata --out results/geodata`。Windows 下可追加 `--emf` 导出 EMF 图件。

## 数据来源

| 数据 | 提供方及用途 | 仓库提供的内容 |
|---|---|---|
| 1,000 组灾前光学、灾中雷达和新增淹没标签 | [2026 年亚太地区大学生数学建模竞赛组委会](https://www.saikr.com/vse/apmcm26) A 题数据集 1 与 2，供模型训练、评估和迁移对照 | 数据划分、逐幅面积、阈值、训练权重、源文件校验值。原始图块需通过主办方获取 |
| 7 月 3 日 Sentinel-2C | [Copernicus，Earth Search 影像记录](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/S2C_49QCF_20260703_0_L2A)，灾前水体基线 | 研究区四个光学波段、场景分类层和元数据 |
| 7 月 7 日 15:01 AIRSAT-05 VV | [东莞理工学院莞星台](https://eslab.dgut.edu.cn/posts/guang-xi-heng-zhou-liu-lan-shui-ku-fa-sheng)，午后识别和模拟分配 | 模型分类图、测算记录和原始产品编号。原始影像向提供方申请 |
| 7 月 7 日 18:48 GF-3B HH/HV | [国家对地观测科学数据中心](https://noda.ac.cn/datasharing/datasetDetails/6a4db919b4ef44591f2b5ca3)，傍晚识别及双极化回波对照 | 模型分类图、分块统计及原始产品编号。原始影像向数据中心申请 |
| 7 月 7 日晚间参考图 | [Zhou、Cui 与 Zhang 的 Zenodo 第 2 版数据](https://doi.org/10.5281/zenodo.21403922)，7 月 17 日发布 | 30 m 参考证据、有效覆盖和空间对照图层。参考图与傍晚雷达同源，仅用于事后核对 |
| 人口及建成面 | 欧盟委员会联合研究中心 [GHS-POP](https://doi.org/10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE) 与 [GHS-BUILT-S](https://doi.org/10.2905/9F06F36F-4B11-47EC-ABB0-4F8B7B1D72EA) | R2023A 的 2025 年期投影栅格，按研究区裁切 |
| 道路 | [© OpenStreetMap 贡献者](https://www.openstreetmap.org/copyright)，2026 年 7 月 3 日快照 | 道路、节点和边。通行能力由研究情景设定 |
| 土地覆盖 | [ESA WorldCover 2021 v200](https://doi.org/10.5281/zenodo.7254221) | 西部区域的 10 m 用地分类，用于解释误报面积构成 |

## 结果核对

- 在午后同一景影像上，换用匹配随机森林后，候选新增淹没占比由 3.09% 升至 4.77%，南部 36 个符合覆盖条件的网格中有 29 个提高了核查优先级。
- 在 181 包均可重新分配时，换模型使 51 包改向。锁定首批 136 包后，余下 45 包中有 25 包改向。
- 单独使用后来发布的参考图更新需求，全天和锁定首批两种情景分别有 33 包和 31 包改向。这组结果属于事后模拟。

已取得源数据的读者可按[导入说明](REPRODUCTION.md#restore-the-inputs)运行 `restore_inputs.py`，再用 `scenes` 或 `rebuild` 重算。各数据集的署名、使用条款和处理过程见[数据说明](DATA_SOURCES.md)。

## 代码许可与数据使用

[MIT 许可证](../LICENSE)仅适用于本项目自编的 Python 源码，包括 [floodstudy/](../floodstudy/) 目录中的 Python 文件、[reproduce.py](../reproduce.py) 和 [restore_inputs.py](../restore_inputs.py)。再分发代码时请保留版权和许可声明。

数据集、派生结果表、图件、模型权重和文档均不在本次 MIT 授权范围内。各来源的使用条件及署名要求见[数据来源说明](DATA_SOURCES.md)。第三方软件沿用各自的许可证。
