# 默认实施决策清单（供审核）

> 本清单列出**你没有明确指定、我按默认实施**的所有细节。每条给出：决策内容、
> 理由、改动位置、如不同意应如何调整。审核时请逐条标记 ✅ / ❌ / 修改意见。
> 设计依据见 `GCGM-technical-design.md`；本清单只覆盖"设计未明确 → 实施时拍板"的部分。

## A. 切片与坐标（gcgm/tiling/）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| A1 | tile 1024、**stride 内核重叠 25%（256px）**、上下文 padding 64px | 1024 匹配 SAM2 输入；64px 上下文与 border_band 一致。改：`PipelineConfig.overlap/context` |
| A2 | **相邻 tile 的 core（有效区）彼此重叠 25%**，而非"core 互斥 + overlap 只在上下文带" | 简化实现且与 SAHI 惯例一致：重叠区由两个 tile 独立预测，交给 E_corr 去重。若改为互斥 core（Remote SAMsing 式），只动 `TileGrid._axis_starts` |
| A3 | 大图按普通 ndarray 处理；GeoTIFF/rasterio **未接入**（数据集不在本期范围） | 接入时在 pipeline 入口加 `rasterio` windowed read 即可，接口不变 |
| A4 | 图像尺寸非 tile 整数倍时，**末行/末列 core 缩小**（ragged），窗口按可用像素提取 | 保证全覆盖且不重复采样 |

## B. 第一遍检测器（gcgm/models/，configs/）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| B1 | Prompter 采用 **anchor-based**（RPN/RoI），query-based 仅留接口未实现 | 设计文档 §3.2 的既定选择 |
| B2 | SAM2 backbone 为 **sam2.1_hiera_b+**、`num_maskmem=0`（图像模式）、冻结 | 设计文档 P0 要求；换模型只改 config |
| B3 | SAM2 **decoder 默认冻结**（config 里 `trainable=False` 的 backbone + 冻结 decoder），与 RSPrompter release 配置（decoder 可训）不同 | 更保守、训练更稳。若 G1 掉点，把 `GeoPromptMaskHead` 里 backbone wrapper 的 decoder 设为可训（RSPrompter 的做法） |
| B4 | `point_emb` 头**逐层照搬** RSPrompter（RoI 14×14 → conv s2 → MLP → 5 点 embedding，sin+cos 技巧） | 保真移植，减少复现风险 |
| B5 | mask 分支 loss/predict **移植 RSPrompter 的全图视野覆写**（`get_targets` 取全图 GT、preds 插值到 target 尺寸、`_predict_by_feat_single` 按 batch_input_shape→ori_shape 还原）；`mask_size=256`（RSPrompter 用 crop 1024，取 256 省显存，GT 细节略降） | SAM decoder 输出本就是全图视野，RoI-local target 语义错位（审核 B2 修复） |
| B6 | 归一化放在 mmdet `data_preprocessor`：mean/std = SAM2 原生值（RGB 序）、`bgr_to_rgb=True`；wrapper **不做**二次归一化 | 审核修复 B1：归一化必须在数据侧完成一次且仅一次 |
| B7 | 训练配方：1024 crop、scale jitter (0.1,2.0)、**100 epochs**（RSPrompter 用 300）、AdamW lr 1e-4、batch 2/GPU | 先 100 看曲线；改 `max_epochs` |
| B8 | `num_classes=15`（iSAID 类别表**未内置**，只留 `num_classes` 与 COCO 标注接口） | 数据集不在本期范围 |

## C. E_corr 图（gcgm/graph/）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| C1 | 门控：跨 tile 且窗口重叠、扩 1.5×bbox 相交、质心距 < 2.0×max(scale) | 纯几何、零成本；参数在 `gate_pairs` 签名 |
| C2 | 启发式打分权重 **0.35·IoU_box + 0.35·IoU_mask + 0.2·cos + 0.1·(1−JS)**；无外观 token 时 cos 取 0.5 中性值 | v1 免训练；权重在 `CorrHeuristic.__init__` |
| C3 | 边阈值 **0.5**；tile-pair 内 **匈牙利匹配（scipy 缺失时贪心回退）** | 匹配是硬机制、阈值是工程值 |
| C4 | 整合为**单步 Union-Find**（按更小 nid 挂靠，确定性），不做迭代重估 | 防 transitive mega-segment |
| C5 | 节点过滤：score ≥ **0.3** + NMS IoU **0.5**、每 tile 上限 300 | `FirstPassConfig` |
| C6 | `cls_logits` 布局约定：**背景类在最后一位**（mmdet 约定），图特征用前 K 维 softmax | 若换 detectotron 约定需改 `InstanceNode.class_probs` |
| C7 | `obj_token` 取 **SAM2 obj_ptr**（grilling Q8 确认，替代原"RoI 特征"默认）：E_corr 配对用**第一遍 b+ 自己的** obj_ptr（同模型内自洽）；第二遍记忆的指针由 **l 模型在邻居对齐 crop 上现算**（`GeoSAM2Base.encode_object_pointer`，随 bank 缓存），pass-1 token 永不进入 pass-2 记忆通路（两遍异构模型 token 空间不同，见 J-Q11） | 两遍异构下的空间自洽；RoI 特征降级为消融对照 |

## D. 记忆与第二遍（gcgm/memory/，gcgm/models/geo_base.py, refiner.py）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| D1 | 邻居 memory **在精修时现算**（对齐 crop 上跑 `_encode_new_memory`），而不是 pass-1 后预存 tile 级 memory | 设计文档 §3.5 的对齐要求；tile 级预存留给"非对齐消融" |
| D2 | 触发条件：`border_ratio ≥ 0.05` **或** 最高边分 ≥ 0.5；top_k=2、边分下限 0.5 | `RefinerConfig` |
| D3 | 对齐 crop 尺寸 **1024**、以实例 bbox 中心**精确居中**（不 clamp；越界部分零填充；仅当整图小于 1024 时才居中于图） | 审核 M2 修复：clamp 会使当前实例与邻居 crop 的相对位置不一致，破坏 RoPE 对齐前提 |
| D4 | prompt 用 **box**（两点 label 2/3），**不喂第一遍 mask**（防平凡复制，mask prompt 留作消融） | 设计文档修订 #5 |
| D5 | 邻居的全部 obj_ptr token **连续拼在 memory 序列最尾部**（每指针拆 C/mem_dim=4 个 token），GeoPE 用独立小头投影 | 审核 M1 修复：RoPEAttention 只豁免尾部连续块，交错排布会错误旋转指针 token |
| D6 | 邻居 mask 作为 memory 输入时，二值化后放大成 ±10 logits 再走 sigmoid 通路 | 对齐 `_encode_new_memory` 的 sigmoid 语义 |
| D7 | 无邻居可达时复刻原生首帧行为：`curr += no_mem_embed` 后**直接进 SAM 头**（不构造 memory token、不跑 memory attention） | 审核 B3 修复：与 sam2_base.py:651-657 的 `directly_add_no_mem_embed` 语义一致 |
| D8 | GeoPE：8 频 Fourier(Δ/1024) + log1p 距离 + 方向 sin/cos + log 尺度比 → 2 层 MLP → 64 维；memory 与 pointer 两个头共享 trunk | `geo_pe.py`；M4 才训练它，当前随机初始化 |
| D9 | 第二遍**全程 training-free**（GeoPE 也随机初始化，仅前向） | 设计主张；M4 后可训练 GeoPE |
| D10 | SpatialMemoryBank 作为 **refiner 的对齐记忆缓存**接入：邻居的对齐 crop 记忆与当前实例无关、只算一次并按 nid 缓存复用；写入经 admission（iou ≥ 0.35 且类熵 ≤ 0.9·ln K），"border 截断或有高置信边"的写入条件由 `min_edge_p` 检索结构性地保证 | 审核 M5/m8 修复：bank 不再游离于管线外，同时消除邻居重复编码 |
| D11 | 邻居窗口 mask 传入 memory encoder 前**不做**非重叠约束（`non_overlap_masks_for_mem_enc` 沿用模型配置默认） | 每实例独立编码，天然不重叠 |

## E. 拼接与类别（gcgm/stitch/）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| E1 | 每个组件**只取一个最优观察**（精修结果优先按 refined IoU；否则最低 border_ratio），**不做碎片几何并集** | 防 seam/mega-segment；补全交给精修 |
| E2 | 跨组件像素重叠用**得分仲裁**（高分拥有）；label map 按分数升序绘制保持一致 | `paint_fragment` / `instances_to_label_map` |
| E3 | 类别融合：`Σ w_j·logits_j, w_j = score_j·P_corr`，logits 域加权平均后 softmax | `posterior_fusion.py` |

## F. 流程与工程（gcgm/pipeline/，tools/）

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| F1 | `FirstPassEngine.detect_fn` 支持 `(window)` 或 `(window, tile)` 两种签名（按参数数自适应） | 测试 stub 需要感知 tile；生产 mmdet 封装单参 |
| F2 | `GCGMPipeline` 每张图**重建 TileGrid**（不缓存特征） | 特征缓存属优化项，接口已留（`SAM2Feat.detach_cpu`） |
| F3 | 顺序基线复用全部 E_corr 机制，**只把检索策略换成"扫描序最近观察"** | 保证消融只归因于 memory topology |
| F4 | `tools/test.py --mode full` 的全图 COCO AP 需要 pycocotools + 全图 GT；无 GT 时输出诊断指标 | 评测机依赖，见 requirements |
| F5 | 项目命名为 `gcgm`，包结构按设计文档 §4（mmdet 集成部分独立在 `models/mmdet_heads.py`、`models/detector.py`，无 mmdet 时不被导入） | 保证轻量测试随时可跑 |

## G. 环境

| # | 决策 | 理由 / 调整方式 |
|---|---|---|
| G1 | 本机验证环境 `D:\envs\gcgm`（conda，Python 3.10，**CPU torch 2.13** + sam2 本地安装 + numpy/scipy/pytest/pyyaml） | C 盘已满；sam2 要求 Python ≥3.10。GPU 训练机按 environment.yml 的 gpu 分组安装 |
| G2 | sam2 从**本地 refs/sam2 源码安装**（未走 GitHub 网络） | 网络受限；版本与 refs 快照一致 |
| G3 | mmdet/mmengine/mmcv **未在本机安装**（Windows 无预编译 mmcv），对应代码经子代理对照 RSPrompter 原码逐行审核（含 mask 头全图视野覆写、归一化链路）但未运行 | 训练机安装；见 requirements.txt 分组 |

## H. 审核后修订记录（2026-08-15）

子代理对照设计文档审核（判定 FAIL）后的修复，全部已落实并回归测试：

| 审核编号 | 严重级 | 修复内容 |
|---|---|---|
| B1 | blocker | 训练/推理归一化移入 data_preprocessor（SAM2 RGB mean/std），消除 0-255 裸输入 |
| B2 | blocker | GeoPromptMaskHead 移植 RSPrompter 的 get_targets/loss_and_target/_predict_by_feat_single 全图视野覆写（models.py:1700-1784） |
| B3 | blocker | 无邻居分支复刻原生 `directly_add_no_mem_embed` 语义（加嵌入后直进 SAM 头），消除形状崩溃 |
| M1 | major | obj_ptr token 改为连续拼接在 memory 序列尾部，恢复 RoPE 豁免语义 |
| M2 | major | 对齐 crop 精确居中不 clamp（越界零填充），保住质心对齐前提 |
| M3/M4/M6 | major | detect_fn 改 `init_detector`（真正加载权重）、BGR letterbox 到 1024、定长 cls_logits |
| M5/m8 | major | SpatialMemoryBank 接入 refiner 作对齐记忆缓存（准入 + 复用，消除重复编码） |
| m1/m2/m3/m6 | minor | tile 文档修正、boundary AP 改 GT 注解级过滤、pipeline yaml 字段全量透传、死代码清理 |
| 设计文档 | — | §3.5 伪代码同步修订（ptr 尾部排布 + no_mem 语义 + 居中说明） |

已知未修（记录在案）：m4（成本指标）、m5（isaid_prep 数据准备，数据集不在本期）、
m7（mmdet 头内重复 backbone 实例，行为正确、显存翻倍，训练机上合并引用）、
m9（logits 域融合保留并标注）、m10（gate_pairs 空间哈希优化，大图时再做）、
N8 部分（记忆 bf16 化 + 容量 4096 已实现；CPU offload 未实现——单图内缓存生命周期，
GPU 常驻即可，超大图可调 `RefinerConfig.bank_capacity`）。

## I. 第二轮复核后的修复（2026-08-15，同日）

复核判定核心库已达标，剩余缺陷集中在推理接线，全部修复：

| 复核编号 | 严重级 | 修复内容 |
|---|---|---|
| N2/N3/N4 | blocker | `tools_lib/detect_fn.py` 重写：抽出纯函数 `letterbox_window`（等比缩放进 1024²、短边补零、**不截断**、返回**真实** scale_factor），RGB→BGR 翻转后再喂 test_step（data_preprocessor 翻回）；metainfo 的 img_shape/batch_input_shape/scale_factor 与缩放严格一致，bbox/mask 经 mmdet rescale 链路精确还原窗口坐标。新增 `tests/test_detect_fn.py` 4 项坐标往返回归测试（含 1152² 内部 tile、ragged 窗口） |
| N1 | major | `SpatialMemoryBank.clear()` 新增；`GeoSAM2Refiner.refine()` 每图入口清空 bank（nid 每图重编号，杜绝跨图记忆污染） |
| N5 | minor | admission 拒绝的邻居记忆**既不缓存也不使用**（原实现只挡了缓存） |
| N6 | minor | `geo_base.py` 模块 docstring 更新为"空间记忆在前、指针连续在尾" |
| N7 | minor | config `mask_size=(256,256)` 元组，消除空分支形状歧义 |
| N8 | minor | 记忆缓存 bf16 存储 + `RefinerConfig.bank_capacity=4096` 可配置（CPU offload 记录为已知未修，见上） |

修复后测试 **42/42 通过**。

## J. 用户确认记录（grilling 会话，2026-08-15）

方法论：mattpocock/skills 的 grill-me/grilling（设计树 + 前沿轮次拷问，skill 已存
`.zcode/skills/grilling/SKILL.md`）。15 题全部落定，以下结论**优先于上文同主题的默认值**：

| 题 | 决策 | 用户确认的结论 |
|---|---|---|
| Q1 | 数据集 | iSAID，**用户手动下载**，到位后先做 smoke；不用 WHU/NWPU 替代 |
| Q2 | 算力 | 笔记本 1660Ti（仅 CPU 验证/小探针）；**服务器 4×RTX 4090**（DDP、hiera_l、全部基线可行） |
| Q3 | A2 | tile core **重叠 25%** 维持 |
| Q4 | D9 | 第二遍 **training-free** 作为方法主张（LoRA 仅 G3 失败后手） |
| Q5 | B3 | P0 **decoder 冻结起步**，G1 掉点 1-2 以上再解冻 |
| Q6 | B2 | 第一遍 **hiera_b+**、第二遍 **hiera_l**（异构两遍=效率卖点） |
| Q7 | C2 | E_corr **双轨**：heuristic 先跑通 G2，数据到位即换 MLP |
| Q8 | C7 | 外观 token 切换 **SAM2 obj_ptr**（见 C7 修订） |
| Q9 | E1 | 拼接**单最优观察 + 分数仲裁、拒绝并集**维持 |
| Q10 | 论文 | 按**主会（CVPR/ICCV 级）**设计：boundary AP、顺序不变性、graph vs post-hoc、双记忆分流四组核心实验不可裁 |
| Q11 | token 空间 | **选项一**：两遍异构、各空间自洽——E_corr 用 b+ obj_ptr；pass-2 记忆指针由 l 现算（`encode_object_pointer`，已实现并测试）；备选"两遍同 l"被否 |
| Q12 | isaid_prep | **训练侧**丢弃相交 <32×32px 或 <10% 面积的碎片；**评测侧**全量保留（含 gid）；切片复用 `TileGrid` 单一事实来源 |
| Q13 | B7 | **batch 2/GPU × 4 = global 8，AdamW 1e-4，100 epochs 先行**；不开 auto-scale（G1 可比性优先） |
| Q14 | 基线 | **三个全跑**：sam-mosaic 原版 + 我们 posthoc 模式 + RSPrompter(SAM-vit-h) 同协议复现 |
| Q15 | 提前探针 | **批准**：数据/服务器到位前，本机跑"有/无 identity memory"定性对照（sam2.1 真实权重，`experiments/qualitative_probe.py`，论文图素材复用） |

**遗留到实验后再 grill 的**（依赖 G2/G3 数据，届时再开一轮）：C3 边阈值语义、
D2 触发阈值、D10 准入阈值、E3 融合域（logits vs posterior）消融取舍。

**Q11 代码改造已落地**：`GeoSAM2Base.encode_object_pointer`（mask 作为 dense
prompt 走原生 `_forward_sam_heads` 拿本模型 token）+ refiner 邻居路径接入 + stub
更新；真实 sam2 端到端测试覆盖该路径。
