# GCGM — Graph-Conditioned Geospatial Memory for SAM2

超大遥感影像的多类别实例分割：把 SAM2 为视频设计的一维时间记忆，重构为
**二维、全局坐标感知、由跨窗实例对应关系（E_corr）驱动**的记忆机制。

- 设计文档：`docs/GCGM-technical-design.md`（架构与代码事实依据）
- 完整介绍：[PROJECT-OVERVIEW.md](PROJECT-OVERVIEW.md)
- 交接文档（接力 AI 必读）：[HANDOVER.md](HANDOVER.md)
- 默认实施决策清单：[DEFAULT-DECISIONS.md](DEFAULT-DECISIONS.md)（**待你审核**）
- 模块功能说明：[MODULES.md](MODULES.md)
- 环境：[environment.yml](environment.yml) / [requirements.txt](requirements.txt)

## 一分钟架构

```
大图 ──① tiling(1024/overlap 256)──► 逐 tile 独立检测（pass 1）
        SAM2 encoder(冻结) → FPN adapter → RPN/RoI(类别) → point_emb → SAM2 decoder(mask)
   ──② E_corr 图: gating → 打分(启发式/MLP) → tile-pair 匈牙利 → Union-Find
   ──③ 第二遍(只对边界实例): 质心对齐 crop → 邻居 identity memory(现算)
        + 2D GeoPE → SAM2 MemoryAttention(冻结) → box prompt → 精修 mask
   ──④ 类别后验融合 + 全局拼接 ──► 全图多类别实例
```

核心主张：**实例 → 二维图检索 → 相关记忆 → SAM2 memory attention**，而非
tile 序列伪视频；两阶段结构保证扫描顺序无关。

## 快速开始

```bash
# 环境（见 environment.yml）
conda env create -f environment.yml && conda activate gcgm
pip install -e .            # 本包
# GPU 训练机额外安装 sam2 与 mmdet 栈（见 requirements.txt 注释）

# 训练 pass-1（P0，数据集就位后）
python tools/train.py configs/gcgm_anchor_isaid.py

# patch 级评测 / 全图两遍评测
python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode patch
python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode full \
    --pipeline-config configs/pipeline_default.yaml

# 单张大图推理
python tools/infer_large_image.py BIG.png --detector-ckpt CKPT.pth --save-labelmap

# 训练 E_corr 打分器（对应 GT 自动生成后）
python tools/train_corr_scorer.py --pairs corr_pairs.npz --out ckpts/corr_mlp.pt

# 测试（无 pytest 也可）
python tests/run_all.py            # 全部 36 项
python tests/run_all.py test_graph test_integration
```

## 测试覆盖

`tests/run_all.py`：36 项测试，全部可在 CPU 上运行。
- 纯逻辑：tiling 网格/坐标往返、E_corr 门控/匈牙利/整合、GeoPE、记忆库准入检索、
  后验融合、拼接仲裁、全部评测指标
- 集成：stub 检测器 + stub SAM2 走完整两遍管线（几何、去重、顺序不变性、类别融合）
- **真实模型**：`test_sam2_shapes.py` 在装有 sam2 的环境中用随机权重验证
  GeoSAM2Base 的记忆通路张量流与 GeoSAM2Refiner 端到端编排

## 目录

```
gcgm/                  主包（tiling/graph/memory/models/stitch/pipeline/evaluation）
configs/               mmdet 训练配置 + 推理 pipeline 配置
tools/                 train / test / infer / train_corr_scorer
tests/                 36 项测试 + 免依赖运行器 run_all.py
```

## 许可

Apache-2.0（移植自 RSPrompter Apache-2.0 代码的部分保留其版权声明要求；
SAM2 官方代码 Apache-2.0/BSD-3，见 refs/）。
