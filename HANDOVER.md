# 交接文档（HANDOVER）

> 面向**接力的 AI 助手**。读完本文 + [PROJECT-OVERVIEW.md](PROJECT-OVERVIEW.md)
> 即可上手。人类用户审核用文档是 [DEFAULT-DECISIONS.md](DEFAULT-DECISIONS.md)。

## 0. 三十秒定位

项目：**GCGM**——SAM2 时间记忆 → 二维地理空间记忆（图检索驱动），超大遥感
影像多类别实例分割，两阶段、顺序无关、第二遍 training-free。仓库即本目录，
远端 `origin = https://github.com/Wangcheng238686/gcgm.git`。

**必读文件顺序**：
1. `PROJECT-OVERVIEW.md`（方法与结构总览）
2. `docs/GCGM-technical-design.md`（技术方案——所有设计决策的唯一基线，含对参考代码的 file:line 引用）
3. `MODULES.md`（每个模块做什么、在哪）
4. `DEFAULT-DECISIONS.md`（约 40 条实施默认值 + 三轮审核修订记录 A-I 节）
5. 本文剩余部分

参考代码（只读，**在仓库外**）：`../refs/sam2`、`../refs/rsprompter`（关键文件
`mmdet/rsprompter/models.py` 与 `configs/rsprompter/_base_/rsprompter_anchor.py`）、
`../refs/sam-mosaic`（Remote SAMsing 基线实现）、`../refs/sahi`。
若 refs/ 不在你环境里：sam2 = github.com/facebookresearch/sam2，
RSPrompter = KyanChen/RSPrompter（release 分支），sam-mosaic = osmarluiz/sam-mosaic。

## 1. 环境事实（本机 Windows）

| 项 | 值 |
|---|---|
| 验证环境 | `D:\envs\gcgm`（conda，Python 3.10，CPU torch 2.13，**sam2 已从本地 refs 源码安装**） |
| 跑测试 | `D:\envs\gcgm\python.exe tests\run_all.py`（免 pytest；期望 **42/42**） |
| 另一环境 | `C:\Users\Catcher\.conda\envs\pytorch`（torch 2.8+CUDA，无 sam2，勿用于本项目） |
| 磁盘约束 | **C 盘几乎满**（勿在 C 盘装任何大包）；D 盘充足；conda/pip 用清华镜像快，GitHub 直连极慢（~30KB/s） |
| 本机没有 | mmdet/mmengine/mmcv、pycocotools、GPU 上的 sam2 → mmdet 相关文件只经过静态审核，未真实运行 |

环境定义文件：`environment.yml`（conda，含 gpu 分组注释）、`requirements.txt`。

## 2. 当前状态（截至 2026-08-15）

**已完成**：
- 全部代码模块（见 MODULES.md）：tiling / graph / memory / models（含 mmdet 训练栈）/ stitch / pipeline / evaluation / tools / configs
- 42 项测试全绿（含 3 项真实 sam2 随机权重验证——`tests/test_sam2_shapes.py`，无需下载 ckpt）
- 独立子代理对照技术方案三轮审核：6 blocker + 7 major 全部修复，终判 **PASS_WITH_MINOR**
- git 已关联远端；数据集相关内容全部是占位符（用户明确"先不用管数据集"）

**未完成（按优先级）**：
1. `experiments/qualitative_probe.py`（**用户已批准，grilling Q15**）：sam2.1 真实权重
   （hf-mirror ~15min）在本机跑"有/无 identity memory"定性对照——G3 最大风险的最早探测
2. `gcgm/tiling/isaid_prep.py`：iSAID 全图+多边形 → 重叠 tile COCO 标注 +
   `global_instance_id` 保留（**用户正在手动下载 iSAID**；碎片规则已定：训练丢弃
   <32²px 或 <10% 面积、评测全保留，grilling Q12；消费端接口已就绪并测试）
3. GPU 训练机（4×4090）装机 + 两个 smoke test（见 §4）→ P0 训练（配方已定：
   batch 2/GPU×4、AdamW 1e-4、100ep，grilling Q13）
4. E_corr MLP 训练数据（由 2 产出 pair 特征 npz）→ `tools/train_corr_scorer.py`
5. G1-G3 gate 实验；基线三跑（sam-mosaic 原版 + posthoc + RSPrompter 同协议，grilling Q14）
6. M4 上下文记忆（E_spa → context tokens，Identity/Context 双记忆消融）、
   M5 论文实验与成本报告（对应 minor 项 m4）

**用户待办**：下载 iSAID（进行中）；首次上训练机跑 smoke test；实验数据出来后
再开一轮 grilling 定 C3/D2/D10/E3 阈值（见 DEFAULT-DECISIONS J 节遗留清单）。

## 3. 接力时最容易踩的坑（前人已付学费）

1. **坐标系统约定**：实例几何统一存全局像素坐标；mask 表示为
   `MaskFragment(局部bool数组 + 全局原点)`；`InstancePred` 是 tile 窗口局部坐标。
   构造节点时 mask 必须是**窗口坐标系里覆盖全局 box 的数组**（写错会静默得到
   IoU=0——初版测试就犯过）。
2. **类别 logits 约定**：`[K] 前景 + 背景在最后一位`（mmdet 约定）；下游
   `class_probs()` 丢弃末位再 softmax。`detect_fn` 目前用定长 one-hot 替身
   （真 soft logits 需扩展 bbox head 输出，见其注释）。
3. **memory token 排布**：空间记忆在前、**全部 obj_ptr 拆分 token（每个 256 维
   指针 → 4 个 64 维 token）连续拼在序列尾部**——RoPEAttention 只豁免最后
   `num_obj_ptr_tokens` 个 key。交错排布会静默错位（审核 M1，有运行时验证）。
4. **对齐 crop 不许 clamp**：`make_aligned_crop` 精确居中、允许负 origin、
   extract 零填充。clamp 会破坏"当前特征与邻居记忆同坐标系"的前提（审核 M2）。
5. **nid 每图从 0 重编号** → `GeoSAM2Refiner.refine()` 入口必须 `bank.clear()`
   （已实现，勿删；审核 N1）。SpatialMemoryBank 缓存的是邻居的**对齐 crop 记忆**，
   与当前实例无关所以可复用；admission 拒绝的记忆既不缓存也不使用。
6. **detect_fn 输入链**：pipeline 窗口是 RGB；喂 mmdet 前要 RGB→BGR 翻转 +
   `letterbox_window`（等比缩放进 1024²、真实 scale_factor、绝不截断）；
   归一化只在 data_preprocessor 做一次（SAM2 的 RGB 序均值方差）。这整条链
   有 4 项回归测试（`tests/test_detect_fn.py`）。
7. **mmdet mask 头是全图视野**：SAM decoder 的输出在整幅输入图坐标系，
   `GeoPromptMaskHead` 覆写了 get_targets/loss_and_target/_predict_by_feat_single
   （移植自 RSPrompter models.py:1700-1784）——不要退回 FCNMaskHead 原生逻辑。
8. **惰性导入是刻意设计**：sam2/mmdet/scipy/pycocotools 全部函数内导入或降级
   （scipy 缺失→贪心匹配，pycocotools 缺失→boundary AP 报错提示），保证轻量
   环境可跑测试。新增代码请保持该约定。
9. **detect_fn 双签名**：`FirstPassEngine` 自适应 `(window)` 或 `(window, tile)`
   ——测试 stub 靠它感知 tile；改引擎时勿破坏。
10. **obj_ptr 空间规则（grilling Q11）**：两遍是**异构模型**（pass-1 b+ /
    pass-2 l），token 空间不同——E_corr 配对只用 pass-1 的 obj_ptr（同模型内
    自洽）；pass-2 记忆里的指针必须由 pass-2 模型经
    `GeoSAM2Base.encode_object_pointer` 现算（随 bank 缓存）。**任何把 pass-1
    token 塞进 pass-2 memory attention 的代码都是 bug**。

## 4. 首次上 GPU 训练机（按序）

```bash
# 1) 装环境（environment.yml 的 gpu 分组：CUDA torch + sam2 + mmdet 栈）
# 2) smoke test A：训练 50 iter 看 loss 收敛信号
python tools/train.py configs/gcgm_anchor_isaid.py --work-dir work_dirs/smoke
# 3) smoke test B：小图推理，人工核对 bbox/mask 与窗口坐标对齐
python tools/infer_large_image.py SMALL.png --detector-ckpt CKPT.pth --save-labelmap
# 通过 → 审核结论可从 PASS_WITH_MINOR 升级为 PASS
```

## 5. git 与本次提交

- 本仓库独立于外层 workspace 仓库；分支 `main`；远端 origin 已关联
- 本次提交为**首个 commit**：全部代码 + 文档（docs/GCGM-technical-design.md
  已从仓库外复制入库，此后以仓库内版本为准）
- `.gitignore` 排除 `work_dirs/ ckpts/ pretrain/ data/ *.pt *.pth` 等
- 若远端已有初始化提交：`git pull origin main --allow-unrelated-histories` 后再 push

## 6. 审核史（三轮，独立子代理执行）

| 轮次 | 判定 | 修复要点 |
|---|---|---|
| 1 | FAIL | B1 mmdet 归一化缺失、B2 mask 头 RoI/全图视野错位、B3 无邻居崩溃（运行时复现）；M1 ptr 交错排布、M2 crop clamp、M3/M4/M6 detect_fn 接线、M5 记忆库游离 |
| 2 | FAIL（收窄） | N2/N3/N4 detect_fn 通道错序+窗口截断+假 scale_factor；N1 记忆跨图污染；N5-N8 minor |
| 3 | **PASS_WITH_MINOR** | 0 blocker / 0 major；剩余 minor 见 DEFAULT-DECISIONS「已知未修」（m4 成本指标、m5 isaid_prep、m7 头内重复 backbone、m9 logits 域融合、m10 gate 空间哈希、bank CPU offload） |

完整过程与逐项证据在会话记录中；设计文档 §3.5 伪代码已随审核同步修订。

## 7. 给接任者的建议路线

1. 先跑一遍 `tests/run_all.py` 确认 42/42（环境健康检查）
2. 读 §3 的坑 → 读 docs/GCGM-technical-design.md §3.3-3.5（方法核心）
3. 从「未完成清单」第 1 项（isaid_prep）开始——它解锁后面所有 gate 实验
4. 任何设计层面的改动：先改 docs/GCGM-technical-design.md 并说明理由，
   再动代码，再补测试（本项目的设计-代码-测试-审核闭环是质量基线）
5. 每 2 个月查新 "SAM2 memory + remote sensing / large image"（撞车监测）
