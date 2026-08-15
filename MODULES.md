# GCGM 模块功能说明（MODULES.md）

> 状态：完整实现 + 子代理对照设计文档审核三轮，最终判定 **PASS_WITH_MINOR**
> （0 blocker / 0 major；剩余 minor 见 DEFAULT-DECISIONS.md「已知未修」）。
> 测试：**42/42 通过**（`python tests/run_all.py`，CPU 可跑，含真实 sam2 随机权重的
> memory 通路形状测试与端到端精修测试）。
> 环境验证：`D:\envs\gcgm`（Python 3.10 + torch 2.13 CPU + 本地安装的 sam2）；
> 复现见 [environment.yml](environment.yml)。

## 总览

```
gcgm/
├── utils/       几何与 mask 工具（纯 numpy，无重依赖）
├── tiling/      滑窗切片 + 全局坐标
├── graph/       实例节点 / E_corr 边 / Union-Find 整合
├── memory/      2D 地理位置编码 GeoPE + 空间记忆库
├── models/      SAM2 封装 / anchor prompter / GeoSAM2 记忆核心 / 第二遍精修 / mmdet 训练栈
├── stitch/      类别后验融合 + 全局拼接
├── pipeline/    第一遍引擎 / 两遍全流程 / 伪视频顺序基线
├── evaluation/  correspondence / 重复率 / 一致性 / boundary AP / 扫描顺序
└── tools_lib/   mmdet 检测函数封装 / pipeline 配置装配
```

数据流水线（一张大图进，全图实例出）：

```
image ─▶ TileGrid ─▶ FirstPassEngine(detect_fn) ─▶ InstanceNode[]
              │                                          │
              │                              build_corr_edges ─▶ CorrEdge[] (E_corr)
              │                                          │
              │                                 reconcile ─▶ Component[]
              │                                          │
              └──────────▶ GeoSAM2Refiner（触发实例，对齐 crop + 记忆缓存）
                                                         │
                              fuse_posteriors + stitch_global ─▶ GlobalInstance[]
```

---

## utils/ — 几何基础（`gcgm/utils/geometry.py`）

| 成员 | 功能 |
|---|---|
| `MaskFragment` | 全局坐标系里的布尔 mask（局部数组 + 全局原点），提供 global_bbox / centroid / area |
| `box_iou` / `mask_iou_global` / `border_ratio` | 框 IoU、全局 mask IoU、mask 落入 tile 边界带的比例（触发精修的核心信号） |
| `AlignedCrop` / `make_aligned_crop` | 第二遍的**精确居中**裁剪框（以实例中心为心、允许越界、提取时零填充）——保证当前实例特征与邻居记忆处于同一居中坐标系（RoPE 对齐前提，审核 M2 修复） |
| `paint_fragment` | 全局画布上的实例绘制 + 跨组件逐像素**分数仲裁** |

## tiling/ — 滑窗切片（`gcgm/tiling/tile_generator.py`）

| 成员 | 功能 |
|---|---|
| `TileGrid` | 1024 core、相邻 core 重叠 256px（25%）、窗口外加 64px 上下文；core 联合覆盖全图（末行/列 ragged）；`order()` 提供 raster/reverse/snake/random 四种遍历（扫描顺序研究用） |
| `TileWindow` | 单 tile：padded 窗口 + core（有效区）的全局坐标记录 |
| `local_to_global` 等 | 窗口↔全局坐标变换、box 变换、窗口重叠判定、overlap corridor |

## graph/ — 实例图

| 文件 | 功能 |
|---|---|
| `node.py` | `InstancePred`（tile 内检测输出）→ `InstanceNode`（全局图节点：bbox/mask/posterior/obj_token/border_ratio/gt_gid）；`build_nodes` 批量转换 |
| `scoring.py` | E_corr 七维特征 `[IoU_box, IoU_mask, cos, dist/scale, JS, br_i, br_j]`；`CorrHeuristic`（v1 免训练加权）与 `CorrMLP`（v2 可学习打分器，`load()` 加载训练产物）。类别只经 JS 进特征，**永不作硬条件** |
| `corr_builder.py` | E_corr 三步：`gate_pairs` 硬门控（跨 tile + 窗口重叠 + 扩框相交 + 质心距）→ 打分 → tile-pair 内**匈牙利 1-1 匹配**（scipy 缺失时贪心回退），禁 many-to-one |
| `reconciliation.py` | 单步 Union-Find（确定性挂靠）→ `Component`（同一真实实例的所有观察）；单步不迭代，防 transitive mega-segment |

## memory/ — 记忆层

| 文件 | 功能 |
|---|---|
| `geo_pe.py` | `GeoPositionalEncoding`：把 SAM2 的**时间** PE 替换为**二维相对位置** PE——8 频 Fourier(Δx,Δy) + log 距离 + 方向 sin/cos + log 尺度比 → MLP → 64 维；`for_memory`（空间记忆 token 加性 PE）与 `for_pointer`（指针 token PE）双头共享 trunk |
| `bank.py` | `SpatialMemoryBank`：按 nid 缓存邻居对齐记忆（**每图 clear**，防跨图污染）；`default_admission` 准入（iou≥0.35 且类熵≤0.9·lnK——错误记忆既不缓存也不使用）；FIFO 容量驱逐；`MemoryEntry` 为记忆流通货币（bf16 的 maskmem_features/pos_enc + obj_ptr + 元数据） |

## models/ — 模型层

| 文件 | 功能 |
|---|---|
| `sam2_backbone.py` | `SAM2BackboneWrapper`：冻结 SAM2 encoder（P0 用 `num_maskmem=0` 官方图像模式开关），输出三层 FPN + stride-16 特征与 PE；`normalize_image_uint8` SAM2 原生归一化 |
| `feature_adapter.py` | `FPNLevelAdapter`：SAM2 三层 FPN → mmdet 五级金字塔（s4/8/16/32/64，粗层由 s16 下采样合成）——取代 RSPrompter 的 RSFeatureAggregator 整栈 |
| `anchor_prompter.py` | `PointPromptEmbedder`（RoI 14×14 → 5 点 embedding，sin+cos 技巧，逐层照搬 RSPrompter）+ `SAM2MaskPromptHead`（学到的点 prompt → 冻结 SAM2 mask decoder → 全图视野 256×256 mask + IoU）。**torch-only，可单测** |
| `geo_base.py` | **`GeoSAM2Base`——方法核心**：`encode_identity_memory` 原样复用 SAM2 `_encode_new_memory` 写记忆；`graph_conditioned_sam_heads` 把 E_corr 邻居记忆（空间记忆在前 + 全部 obj_ptr 拆分 token 连续在尾，RoPE 豁免语义与原生一致）经 GeoPE 编码后送入**零改动的** `memory_attention`，再走原生 `_forward_sam_heads` 出 mask；无邻居时复刻原生首帧行为（`no_mem_embed` 加到当前特征、跳过 attention）。全参数冻结，training-free |
| `refiner.py` | `GeoSAM2Refiner`——第二遍编排：触发判定（border_ratio≥0.05 或 边分≥0.5）→ 当前实例与各邻居的**质心对齐 crop** → 邻居记忆现算并经 bank 缓存复用（admission 拒绝即跳过）→ box prompt（两点 label 2/3，不喂第一遍 mask）→ 精修 mask 贴回全局坐标 |
| `mmdet_heads.py` | 训练栈（需 mmdet）：`GeoPromptRoIHead`（bbox 分支标准 + mask 分支走 prompt 头）与 `GeoPromptMaskHead`（含 RSPrompter 的**全图视野** target/loss/decode 三覆写——SAM decoder 输出本就是全图视野，RoI-local target 语义错位） |
| `detector.py` | `GCGMDetector(MaskRCNN)`：backbone=冻结 SAM2、neck=FPN adapter、RPN/RoI 标准，SAM2Feat 穿透传递（RSPrompterAnchor 结构） |

## stitch/ — 融合与拼接

| 文件 | 功能 |
|---|---|
| `posterior_fusion.py` | 组件内类别融合：`Σ score_j·P_corr · logits_j` 加权平均（logits 域，已记录为消融项） |
| `global_stitcher.py` | 每组件**只取一个最优观察**（精修结果按 refined IoU 优先，否则最低 border_ratio）——**不做碎片几何并集**（防 seam/mega-segment，补全交给记忆精修）；跨组件重叠分数仲裁；`instances_to_label_map` 出全图 label map |

## pipeline/ — 流程编排

| 文件 | 功能 |
|---|---|
| `first_pass.py` | `FirstPassEngine`：detector 无关（`detect_fn(window)` 或 `(window, tile)` 双签名自适应），含 score/NMS 过滤；产出全局节点 |
| `full_pipeline.py` | `GCGMPipeline`：**模式 `refine`（完整方法）/ `posthoc`（Remote-SAMsing 式基线：同图无第二遍）**；`PipelineResult` 携带全部中间产物（nodes/edges/components/refined/instances/stats）供诊断 |
| `sequential_baseline.py` | 伪视频顺序基线（消融用）：共享全部 E_corr 机制，仅把记忆检索换成"扫描序最近观察"——任何精度差/顺序方差可归因于 memory topology 本身 |

## evaluation/ — 评测

| 文件 | 功能 |
|---|---|
| `corr_metrics.py` | E_corr Precision/Recall/F1（对自动生成的 global-instance-id GT，独立于最终 AP 归因） |
| `duplicates.py` | DuplicateRate：同一 GT 被 ≥2 个最终实例命中的比例 |
| `consistency.py` | CrossTileConsistency：同组件各观察的 mask IoU + 类别一致率 |
| `boundary_ap.py` | 全图 COCO AP + **AP_boundary**（GT 过滤到边界带注解；需 pycocotools） |
| `scan_order.py` | 四种遍历顺序下的指标均值/方差/极差（顺序不变性主张的量化） |

## tools_lib/ + tools/ + configs/ — 工程接线

| 文件 | 功能 |
|---|---|
| `tools_lib/detect_fn.py` | `letterbox_window`（等比缩放进 1024²、不截断、真实 scale_factor——有 4 项坐标往返回归测试）+ `make_mmdet_detect_fn`（`init_detector` 真加载权重、RGB→BGR、定长 logits、坐标经 mmdet rescale 链路精确还原窗口系） |
| `tools_lib/pipeline_cfg.py` | pipeline yaml → scorer（含 `mlp:<ckpt>` 加载）与 PipelineConfig 的单一装配点 |
| `tools_lib/full_eval.py` | `tools/test.py --mode full` 的编排：全图两遍 + 诊断指标 + 可选 COCO 评测 |
| `tools/train.py` | P0 训练入口（`mmengine.Runner`，configs/gcgm_anchor_isaid.py） |
| `tools/test.py` | patch 级 CocoMetric 评测 / `--mode full` 全图两遍评测 |
| `tools/infer_large_image.py` | 单张大图推理 CLI（实例 json + label map） |
| `tools/train_corr_scorer.py` | E_corr MLP 打分器训练（自动 correspondence GT 的 npz 输入） |
| `configs/gcgm_anchor_isaid.py` | P0 mmdet 配置：SAM2 归一化在 data_preprocessor、mask 头全图视野 target、数据路径占位 |
| `configs/pipeline_default.yaml` | 两遍推理全部超参（tile/overlap/触发阈值/top_k/scorer 等） |

## tests/ — 42 项测试（`python tests/run_all.py`，免 pytest）

| 文件 | 覆盖 |
|---|---|
| `test_tiling.py` (8) | 网格覆盖/重叠、padding、坐标往返、四种遍历、对齐 crop 精确居中（含负 origin） |
| `test_graph.py` (6) | 七维特征、门控排除、匈牙利 1-1（decoy 竞争场景）、整合、打分器 |
| `test_memory.py` (7) | GeoPE 形状/行为、准入、图检索、容量驱逐 |
| `test_stitch.py` (4) | 后验融合、最优观察选择（精修优先）、拼接仲裁、label map |
| `test_evaluation.py` (5) | corr P/R、重复率、跨窗一致性、顺序方差聚合 |
| `test_integration.py` (5) | **完整两遍管线**（stub 检测器 + stub SAM2）：几何、corr、去重、posthoc 基线、四遍历顺序不变性、类别融合 |
| `test_detect_fn.py` (4) | letterbox 不截断、ragged 补零、坐标往返、max side 约束 |
| `test_sam2_shapes.py` (3) | **真实 sam2 包**（随机权重）：记忆通路张量流、空邻居分支、GeoSAM2Refiner 端到端 |

## 与设计文档的对应

设计条目 → 实现位置详见审核报告（三轮）；§3.5 伪代码已随实现同步修订
（指针 token 尾部连续排布 + no_mem 原生语义 + 居中 crop）。所有"设计未明确、
实施时拍板"的默认值见 **DEFAULT-DECISIONS.md**（A-I 九节，含两轮审核修订记录）。
