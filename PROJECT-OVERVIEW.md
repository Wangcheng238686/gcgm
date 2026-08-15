# GCGM 项目完整介绍

> **GCGM = Graph-Conditioned Geospatial Memory**：把 SAM2 为视频设计的一维时间记忆，
> 重构为二维、全局坐标感知、由跨窗实例对应关系（E_corr）驱动的地理空间记忆，
> 用于**超大遥感影像的多类别实例分割**。
>
> 本文是项目的完整介绍（背景 / 方法 / 结构 / 用法 / 状态）；接力开发请再读
> [HANDOVER.md](HANDOVER.md)，各模块细节见 [MODULES.md](MODULES.md)。

## 1. 背景与动机

### 1.1 问题

超大遥感影像（数万×数万像素）必须切片（tile）推理，带来两个结构性损失：

1. **跨 tile 的同一实例被切碎**——目标在 tile 边界被截断，逐 tile 独立分割 + 事后
   合并（NMS/Union-Find）会漏、重、错并（mega-segment）；
2. **tile 内实例缺乏全局上下文**——"这个物体的另一半在邻窗里是什么样"、"周围
   有哪些同类/相关对象"这类信息完全丢失。

### 1.2 为什么是 SAM2 + 记忆改造

SAM2 官方实现把图像/视频统一在 streaming memory 框架下：memory encoder 把
"某帧上对象的预测"编码为空间记忆，memory attention 让后续帧 cross-attend 这些
记忆（`refs/sam2/sam2/modeling/sam2_base.py` 的
`_prepare_memory_conditioned_features` / `_encode_new_memory`）。这条通路天然
适合"**同一对象在另一观察中的状态**"——恰好是跨窗截断实例需要的语义。

但 SAM2 的 memory 组织是**一维时间轴**的：按 frame index 选择、时间位置编码、
伪视频式的顺序扫描。静态二维遥感场景没有时间因果，把 tile 序列伪装成视频帧
会引入扫描顺序依赖（方法学硬伤，见我们的顺序敏感性实验设计）。

### 1.3 创新边界（2026-08 文献环境）

- **Remote SAMsing**（arXiv:2605.00256，开源 sam-mosaic）已占据"SAM2 + 大图
  切片 + 跨 tile 事后合并"（contextual padding + best-match + Union-Find，
  training-free、不碰 SAM2 内部）——因此"SAM2+滑窗+合并"本身不再是创新点；
- Slide-SAM（医学滑窗传播）、SAM2Long/SAMURAI（memory 策略改造）已存在；
- **我们的定位**：把跨窗实例关系从"分割后合并的后处理"**前移为"分割过程中的
  可学习/可检索记忆机制"**——图决定 memory 的写入与读取，而非 tile 顺序。

## 2. 方法（两阶段，扫描顺序无关）

```
大图 ──① tiling(1024 / 重叠25% / 上下文64px)──► 逐 tile 独立检测（pass 1）
        SAM2 encoder(冻结) → FPN adapter → RPN/RoI(类别) → point_emb → SAM2 decoder(mask)
   ──② E_corr 图：硬门控 → 关系打分(启发式/MLP) → tile-pair 匈牙利 1-1 → Union-Find
   ──③ 第二遍（只对边界实例，training-free）：
        触发(border_ratio≥0.05 ∨ 边分≥0.5)
        当前实例与各 E_corr 邻居各取"质心对齐 crop"（精确居中、越界零填充）
        邻居 mask+特征 → SAM2 原生 memory encoder 现算 identity memory（按 nid 缓存复用）
        2D GeoPE(Δx,Δy,距离,方向,尺度比) 替代时间 PE
        → SAM2 原生 memory attention（零改动：空间记忆在前 + obj_ptr 拆分 token 连续在尾）
        → box prompt（不喂第一遍 mask，防平凡复制）→ SAM decoder → 精修 mask → 贴回全局
   ──④ 类别后验沿 E_corr 融合 + 全局拼接（每组件单最优观察 + 分数仲裁，拒绝几何并集）
```

核心主张一句话：**不是 `tile 序列 → 伪视频`，而是 `实例 → 二维图检索 → 相关
记忆 → SAM2 memory attention`**；顺序无关由两阶段结构保证（第一遍的遍历顺序
只影响枚举次序，不影响图与结果——有测试验证）。

方法上四个关键设计决策（详见 [docs/GCGM-technical-design.md](docs/GCGM-technical-design.md)）：

1. **质心对齐 crop**：SAM2 的 memory cross-attention 对 key 施加 2D RoPE；
   跨 tile 的同一实例局部坐标偏移可达整幅 tile，直接喂 tile 级 memory 会空间
   错位。对齐 crop 让当前特征与检索记忆处于同一居中坐标系。
2. **Identity Memory 语义保真**：只有 E_corr 邻居（"同一对象另一观察"）进
   SAM2 原生记忆通路；邻居的 obj_ptr 按原生方式拆成 4 个 64 维 token 连续排
   在序列尾部（RoPE 豁免块语义）。上下文记忆（E_spa，M4）走独立通道，防
   object identity 污染。
3. **Training-free 第二遍**：所有 SAM2 权重冻结，第二遍只是"换 memory 来源"；
   唯一新增模块 GeoPE（随机初始化即可用，M4 才考虑训练）。呼应 SAM2Long/
   SAMURAI 的 training-free memory 改造传统。
4. **去重与补全同机制**：重叠 tile 的重复实例和边界截断实例，统一由 E_corr
   对应关系处理（组件=真实实例），不需要单独的 NMS 合并逻辑。

## 3. 仓库结构与文档地图

```
gcgm/
├── gcgm/                  主包
│   ├── utils/             几何/mask 工具（纯 numpy）
│   ├── tiling/            滑窗切片 + 全局坐标
│   ├── graph/             实例节点 / E_corr / 匈牙利 / Union-Find
│   ├── memory/            GeoPE + SpatialMemoryBank（准入/缓存/检索）
│   ├── models/            SAM2 封装 / anchor prompter / GeoSAM2Base / Refiner / mmdet 训练栈
│   ├── stitch/            类别后验融合 + 全局拼接
│   ├── pipeline/          第一遍引擎 / 两遍全流程 / 伪视频顺序基线
│   ├── evaluation/        corr P-R / 重复率 / 一致性 / boundary AP / 顺序方差
│   └── tools_lib/ tests_lib/   mmdet 接线 / 测试场景
├── configs/               mmdet 训练配置 + 推理 pipeline 配置
├── tools/                 train / test / infer_large_image / train_corr_scorer
├── tests/                 42 项测试 + 免依赖运行器 run_all.py
├── docs/GCGM-technical-design.md   技术方案（唯一设计基线，审核对照物）
├── PROJECT-OVERVIEW.md    本文
├── HANDOVER.md            交接文档（接力 AI 必读）
├── MODULES.md             各模块功能详解
├── DEFAULT-DECISIONS.md   全部默认实施决策（用户审核用，A-I 节）
├── environment.yml / requirements.txt / pyproject.toml
└── README.md              快速开始
```

参考代码（**不入库**，位于仓库外 `../refs/`，只读对照）：
`sam2`（Meta 官方）、`rsprompter`（anchor prompter 移植源）、`sam-mosaic`
（Remote SAMsing，必比基线）、`sahi`（切片工具参考）。

## 4. 环境与验证

### 本机验证环境（已建好）

- 位置：`D:\envs\gcgm`（C 盘满，建在 D 盘）
- Python 3.10 + CPU torch 2.13 + **sam2（从 ../refs/sam2 本地安装）** + numpy/
  scipy/pytest/pyyaml；sam2 官方要求 Python ≥3.10
- 跑测试：`D:\envs\gcgm\python.exe tests/run_all.py` → **42/42 通过**
  （含 3 项用真实 sam2 随机权重的验证——无需下载 checkpoint）

### GPU 训练机（待装机）

见 [environment.yml](environment.yml) 的 gpu 分组：CUDA torch、sam2、
mmdet/mmengine/mmcv（按 CUDA/torch 选预编译 wheel）。装好后先跑两个 smoke
test（见 HANDOVER「首次上训练机」）。

## 5. 使用

```bash
conda activate gcgm && pip install -e .

# P0 训练（数据集就位后； configs/gcgm_anchor_isaid.py 里数据路径是占位符）
python tools/train.py configs/gcgm_anchor_isaid.py

# patch 级评测 / 全图两遍评测（含诊断指标）
python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode patch
python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode full \
    --pipeline-config configs/pipeline_default.yaml

# 单张大图推理
python tools/infer_large_image.py BIG.png --detector-ckpt CKPT.pth --save-labelmap

# E_corr 打分器训练（自动 correspondence GT 的 npz）
python tools/train_corr_scorer.py --pairs corr_pairs.npz --out ckpts/corr_mlp.pt

# 测试（免 pytest）
python tests/run_all.py
```

## 6. 质量保障与当前状态

- **测试**：42 项（tiling 8 / graph 6 / memory 7 / stitch 4 / evaluation 5 /
  集成 5 / detect_fn 4 / 真实 sam2 3），断言验证语义而非形状
- **审核**：独立子代理对照技术方案三轮审核（含运行时实验复现），共修复
  6 blocker + 7 major，最终判定 **PASS_WITH_MINOR**（0 blocker/0 major，
  过程与结论摘录见 HANDOVER §6）；剩余 minor 登记于 DEFAULT-DECISIONS「已知未修」
- **里程碑映射**：代码框架对应 M0-M3 的工程部分全部完成；**尚未做**的是需要
  数据与 GPU 的部分——iSAID 数据准备（isaid_prep）、P0 真实训练、G1-G3 gate
  实验、M4 上下文记忆、M5 论文实验

## 7. 关键外部事实（防撞车与基线）

| 事实 | 对本项目的意义 |
|---|---|
| Remote SAMsing（2026-04，arXiv:2605.00256，开源） | 最强对照基线：独立 tile + contextual padding + 参数无关合并；我们与其差异=「关系前移进 memory」。每 2 个月查新一次 |
| SAM2 官方（Apache-2.0/BSD-3） | memory 通路可替换的结构基础 |
| RSPrompter（Apache-2.0，mmdet 生态） | anchor prompter 移植来源（已忠实移植并按 SAM2 适配） |
| iSAID（15 类 / 65 万实例） | 目标 benchmark：全图+多边形实例标注 → 重切重叠 tile 自动生成 E_corr GT |
