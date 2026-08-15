# GCGM 技术方案：SAM2 图条件化地理空间记忆 × 超大遥感多类别实例分割

> 版本：v1.0（2026-08-15）
> 依据：本地参考代码调研（`refs/` 目录）+ 前期可行性报告 + 评审收敛结论
> 定位：**将 SAM2 的一维时间记忆重构为二维、全局坐标感知、实例关系驱动的记忆，用于超大遥感影像的多类别实例分割**

---

## 0. 参考代码本地布局

| 目录 | 来源 | 内容 |
|---|---|---|
| `refs/sam2/` | github.com/facebookresearch/sam2（main，完整） | SAM2 官方实现，全部模型/训练代码 |
| `refs/rsprompter/` | github.com/KyanChen/RSPrompter（release 分支，关键文件） | `mmdet/rsprompter/models.py`（全部自有模型代码 72KB）、anchor/query 全套 configs、README。该仓库是完整 MMDetection fork（310MB），其余为 mmdet 原生代码，按 pip 依赖安装即可，不需要本地副本 |
| `refs/sam-mosaic/` | github.com/osmarluiz/sam-mosaic（main，完整） | Remote SAMsing（arXiv:2605.00256）官方实现：tiling / contextual padding / best-match + Union-Find 跨 tile 合并 |
| `refs/sahi/` | github.com/obss/sahi（main，完整） | 大图切片工具（`sahi/slicing.py:278 slice_image`、`sahi/predict.py:176 get_sliced_prediction`） |

本文所有代码引用均为上述本地路径，格式 `文件:行号`。

---

## 1. 从参考代码中确认的关键事实（设计依据）

这些是本次源码调研落在真实接口上的结论，方案全部建立在其上。

### 1.1 SAM2 memory 通路（refs/sam2）

**张量与维度**（`sam2/configs/sam2.1/sam2.1_hiera_b+.yaml`）：
- 输入 1024×1024；Hiera+FpnNeck 输出三层特征 `backbone_fpn` = stride 4/8/16，各 256 通道；stride-16 主特征 64×64×256（`hidden_dim=256`）
- `memory_encoder.out_dim=64` → **mem_dim=64**：每条空间 memory 是 64×64×64（4096 个 token）
- `MemoryAttention`：4 层，d_model=256，cross-attention `kv_in_dim=64`，self/cross 均为 RoPEAttention（`rope_theta=10000, feat_sizes=[64,64]`）
- object pointer：256 维（`obj_ptr_proj`，mask decoder 输出 token 投影）
- `num_maskmem=7`（1 个 conditioning + 6 个历史）

**读取路径**（`sam2/modeling/sam2_base.py:497` `_prepare_memory_conditioned_features`）：
- `num_maskmem==0` 时直接跳过 memory 融合（line 515-517）→ **P0 纯图像模式有官方开关**
- memory 选择逻辑全在这一个函数内：按 `frame_idx` 从 `output_dict["cond_frame_outputs"]/["non_cond_frame_outputs"]` 取若干帧的 `maskmem_features`，拉平为 `(HW)B C` 序列，位置编码 = 空间 PE + **时间 PE**（`self.maskmem_tpos_enc`，line 581-583，形状 `[num_maskmem,1,1,64]`）
- object pointer 拼在 memory 序列尾部，`num_obj_ptr_tokens` 计数传给 MemoryAttention（line 646-648）；RoPE 对尾部 pointer token 不生效（`memory_attention.py:66-81` `num_k_exclude_rope`）
- 最终调用 `self.memory_attention(curr, memory, curr_pos, memory_pos, num_obj_ptr_tokens)`（line 667）——**接口是扁平的 memory 张量 + memory_pos，替换"memory 从哪来"完全不需要动 MemoryAttention 本体**

**写入路径**（`sam2_base.py:678` `_encode_new_memory`）：
- `sigmoid(mask) → MemoryEncoder(pix_feat, mask) → {maskmem_features, maskmem_pos_enc}`，可原样复用
- **每条 memory ≈ 64×64×64，bf16 存储 512KB**（video predictor 的实际做法，`sam2_video_predictor.py:781-782`）

**解码路径**（`sam2_base.py:257` `_forward_sam_heads`）：
- `sam_prompt_encoder` 接受点/框（框=两个 label 为 2/3 的点，见 `sam2_video_predictor.py:197-210`）与低分辨率 mask prompt；`sam_mask_decoder` 输出 256×256 logits + IoU + `obj_ptr`
- `use_high_res_features_in_sam=true`：stride-4/8 特征直通 decoder

**状态管理**（`sam2/sam2_video_predictor.py`）：
- per-object `output_dict{cond_frame_outputs, non_cond_frame_outputs}[frame_idx] = {maskmem_features, maskmem_pos_enc, pred_masks, obj_ptr, object_score_logits}`（line 796-802）
- `_run_single_frame_inference`（line 737）= 取特征（带缓存，line 704）→ `track_step` → compact 存储，是第二遍精修的天然模板

**训练入口**：`training/model/sam2.py:25` `SAM2Train(SAM2Base)`（`forward(BatchedVideoDatapoint)`，含点采样迭代器），微调后备用。

### 1.2 RSPrompter anchor prompter（refs/rsprompter/mmdet/rsprompter/models.py）

- `RSPrompterAnchor(MaskRCNN)`（line 54）：HF `SamVisionEncoder` 冻结 backbone → `extract_feat` 同时产出 SAM 最终 embedding（64×64×256，喂 SAM decoder）和 ViT 中间 hidden states（喂 neck）
- `RSFeatureAggregator`（line 988）：从 ViT 第 {1,3,...,31} 层 hidden state 逐层卷积+残差融合成单张 256 通道图；`RSSimpleFPN`（line 1278）再拆成 5 级 FPN（strides 4/8/16/32/64）供 RPN/RoI
- `RSPrompterAnchorRoIPromptHead(StandardRoIHead)`（line 1367）：bbox 分支 = 标准 Mask R-CNN；mask 分支 = `RSPrompterAnchorMaskHead`
- `RSPrompterAnchorMaskHead`（line 1597）：RoI 特征（14×14×256）→ `point_emb`（Conv+MLP）→ **5 个点 prompt embedding**（`sin(x[::2])+x[1::2]` 技巧，line 1671-1672）→ 冻结/可训的 SAM MaskDecoder（image_embeddings 按 RoI `repeat_interleave`，line 1682-1694）→ 256×256 mask + IoU。`class_agnostic=True, multimask_output=False`
- 分类在 bbox head（num_classes+1），mask 是类别无关的 → **多类别 = 检测分支管类别、SAM 分支管形状**，这正是我们要的分工
- 训练配方（`configs/rsprompter/_base_/rsprompter_anchor.py`）：1024 crop、scale jitter (0.1, 2.0)、RandomFlip、300 epochs、lr 1e-4、batch 2/GPU、COCO bbox+segm 评测；backbone 无 PEFT 时冻结、SAM decoder 默认可训（`decoder_freeze=False`，line 60）
- query 版（`RSPrompterQuery`，line 174）作为后续消融，不在主线

### 1.3 Remote SAMsing（refs/sam-mosaic，必须击败的基线）

- contextual padding：`io/reader.py` 按 tile 位置自适应加 pad（tile+2×padding，crop offset 记录有用区）
- 逐 tile 独立分割（multi-pass + 阈值松弛，`core/multipass.py`），不做跨窗信息传递
- 跨 tile 合并：`merge/discontinuity.py` `merge_at_discontinuities` —— 边界接触对 → mutual-best/best-match/min-contact 筛选（line 17-130）→ Union-Find（`find_root`，line 230）
- **参数无关、training-free、不碰 SAM2 内部** —— 与我们方法的分界线：它是"分割后合并"，我们是"关系前移进 memory"

---

## 2. 总体架构

```
超大遥感影像 (GeoTIFF / iSAID 全图)
   │ ① TilingEngine：1024 core + 25% overlap，全局坐标登记（rasterio windowed read）
   ▼
第一遍（逐 tile 独立，可并行）
   ├─ SAM2 Hiera Encoder（冻结）→ backbone_fpn 三层特征（缓存）
   ├─ SAM2FeatureAdapter → 5 级 FPN → RPN → RoI（bbox+类别）        ← 移植 RSPrompter
   ├─ point_emb → 5 点 prompt → SAM2 MaskDecoder（冻结）→ 实例 mask
   └─ 每实例记录：全局 bbox/mask、class posterior、IoU 分、object token、border_ratio
   ▼
② GraphBuilder：E_corr = gating(overlap corridor) → 关系打分 → tile-pair 匈牙利匹配 → 全局 reconciliation
   ▼
第二遍（只对边界实例，按需触发）
   ├─ SpatialMemoryBank：E_corr 邻居的 identity memory（对齐 crop 上现算，复用 _encode_new_memory）
   ├─ GeoSAM2Refiner：质心对齐 crop 重编码 → 图检索 memory + 2D GeoPE → MemoryAttention（冻结）
   │                    → box prompt → MaskDecoder → 精修 mask
   ▼
③ 类别 posterior 沿 E_corr 融合 + 全局拼接（E_corr 连通分量取最佳观察）
   ▼
全图多类别实例分割结果
```

核心主张不变：**不是 tile 序列伪装视频，而是 `实例 → 二维图检索 → 相关记忆 → SAM2 memory attention`**；扫描顺序无关由两阶段结构保证。

---

## 3. 模块设计（对接真实接口）

### 3.1 TilingEngine（`gcgm/tiling/`）

- 核心 1024×1024（匹配 SAM2 输入），overlap 25%（256px）。GeoTIFF 用 rasterio `read(window=...)` 按窗读取；普通大图走 SAHI `slice_image`（`sahi/slicing.py:278`，参数 `slice_height/slice_width/overlap_height_ratio/overlap_width_ratio`）或自写等价物（iSAID 全图为 PNG，自写即可，~100 行）
- **与 Remote SAMsing 的 contextual padding 等价性**：我们的 overlap tile 天然提供上下文（邻居 tile 含本 tile 边界外 256px），第二遍的实例级对齐 crop 进一步提供对象级上下文
- 每个 tile 记录：`(tile_id, x0, y0, core_w, core_h, full_w, full_h)`；所有实例坐标换算到全局像素系
- iSAID 数据准备：从官方全图 + 实例多边形生成重叠 tile，多边形与 tile 求交生成 tile 内实例标注，**同一源实例保留 `global_instance_id`** → E_corr 的 GT 免费自动生成（`ID_i == ID_j ⇒ e_ij=1`）

### 3.2 SAM2FeatureAdapter + AnchorPrompter（`gcgm/models/`，P0）

RSPrompter 需要从 ViT hidden states 里"挖"金字塔（RSFeatureAggregator），SAM2 原生就有，**适配层反而更薄**：

```python
class SAM2BackboneWrapper(nn.Module):   # 替代 RSSamVisionEncoder
    def __init__(self, ckpt='sam2.1_hiera_b+.pt'):
        self.model = build_sam2('configs/sam2.1/sam2.1_hiera_b+.yaml', ckpt)  # refs/sam2/sam2/build_sam.py:71
    def forward(self, imgs):                       # B×3×1024×1024
        out = self.model.forward_image(imgs)       # backbone_fpn: [s4,s8,s16], 各 B×256×H×W
        return out["backbone_fpn"]                 # 直接就是 FPN list
```

- mmdet 侧 neck 简化为 `RSSimpleFPN` 等价的 1×1 conv + 上采样融合（输入 [256,256,256] @ s4/s8/s16 → 输出 5 级，strides [4,8,16,32,64]，与 RSPrompter anchor config 的 RPN/RoI 对齐）
- `RSPrompterAnchorMaskHead` 的 `point_emb` 头**原样移植**（RoI 14×14×256 → 5 点 embedding，`models.py:1641-1651`），唯一改动：SAM decoder 从 HF `SamMaskDecoder` 换成 SAM2 的 `sam_mask_decoder`，直接调 `SAM2Base._forward_sam_heads` 风格的接口——sparse prompt 语义一致（点 embedding），dense prompt 用 `no_mask_embed`
- **P0 配置：SAM2 以 `num_maskmem=0` 构建**（`sam2_base.py:515` 官方图像模式），encoder/decoder/prompt_encoder 全冻结（对齐 RSPrompter `frozen_modules` 做法，`models.py:66-75`；是否解冻 decoder 做一组对照——RSPrompter release 配置是 `decoder_freeze=False`，可训 decoder 是其复现关键之一）
- 训练配方照抄 `rsprompter_anchor.py`：1024 crop / jitter 0.1–2.0 / 300 epochs（实际先跑 100 epochs 看曲线）/ AdamW lr 1e-4 / batch 2×4GPU / `custom_imports` 指到我们的 `gcgm` 包
- num_classes=15（iSAID），评测 COCO bbox+segm

### 3.3 GraphBuilder：E_corr（`gcgm/graph/`）

节点（第一遍输出的过滤后实例，score_thr=0.3 + NMS）：

```python
@dataclass
class InstanceNode:
    nid: int; tile_id: int; gid: int|None          # 全局图内编号 / 源 tile
    bbox_g, mask_g, centroid_g                      # 全局坐标
    cls_posterior: Tensor[16]                       # 15 类 + 背景，保留 soft
    iou_score: float; obj_token: Tensor[256]        # bbox head RoI 特征或 SAM2 obj_ptr
    border_ratio: float                             # mask∩tile边界带 / mask面积，边界带=64px
```

E_corr 三步：

1. **硬门控（零学习）**：实例对只可能来自 overlap corridor（两 tile 的重叠区扩大 bbox 一半）；全局 bbox 相交或质心距 < max(尺度)
2. **关系打分**：`g_ij = [IoU(B_i,B_j), IoU(M_i,M_j), cos(obj_i,obj_j), d_ij/s_i, JS(c_i,c_j), border_ratio_i, border_ratio_j]` → v1 启发式加权 `P_corr = w1·IoU + w2·cos + w3·(1-JS)`；v2 换 MLP 二分类（用 `global_instance_id` 自动 GT 训练，iSAID train 集可产出 ~10⁵ 量级正负样本对）
3. **匹配与整合**：tile-pair 内 `scipy.optimize.linear_sum_assignment`（匈牙利，禁 many-to-one），跨 tile-pair 用 Union-Find（借鉴 `sam-mosaic/merge/discontinuity.py` 的结构但边权来自打分器而非像素接触）

**类别一致性绝不作为硬条件**（两个 tile 对同一物体可能分歧），`argmax c` 相同只作为打分特征。

E_corr 独立评测：correspondence Precision / Recall（对自动 GT），**在 M2 就单独调好**，与最终 AP 解耦归因。

### 3.4 SpatialMemoryBank（`gcgm/memory/`）

```python
@dataclass
class MemoryEntry:
    nid: int                                        # 对应 InstanceNode
    maskmem_features: Tensor[64,64,64] (bf16)       # 复用 _encode_new_memory 产出
    obj_ptr: Tensor[256]
    cls_posterior: Tensor[16]; iou_score: float
    centroid_g: (x,y); scale: float; border_ratio: float
```

- **写入**：只写 `border_ratio ≥ 0.05` 或有高置信 E_corr 边的实例（admission：`α·iou + β·(1-H(c)) − γ·border_ambiguity`，对齐 SAM2Long"错误记忆不无条件写入"的教训）
- 存储量：512KB/条 bf16。单张 iSAID 全图边界实例约几百~几千条 → 数百 MB 量级，CPU offload + 按需上 GPU（video predictor 同款策略，`sam2_video_predictor.py:778-782`）
- **关键设计：memory 在对齐坐标系中现算（而非直接存 tile 级 memory）**，见 3.5

### 3.5 GeoSAM2Refiner：第二遍精修（`gcgm/models/geo_refiner.py`，核心创新）

**触发**：实例 i 满足 `border_ratio ≥ 0.05` 或 `max_j P_corr(i,j) ≥ 0.5`。

**空间对齐（源码调研后新增的关键设计，报告遗漏）**：SAM2 的 cross-attention 对 memory key 施加 2D RoPE（`memory_attention.py:152-153`），video 里相邻帧位移小所以近似对齐；**跨 tile 的同一实例局部坐标偏移可达整幅 tile，直接喂 tile 级 memory 会空间错位**。解决：

1. 对实例 i：以全局 bbox 中心裁 1024×1024 对齐 crop（不足 pad），重跑 `forward_image`（只对触发实例，成本可控）
2. 对每个 E_corr 邻居 j：同样以 j 的质心为中心裁对齐 crop，用第一遍的 j mask 在此 crop 上调 `_encode_new_memory`（`sam2_base.py:678`）现算 identity memory → **i 的当前特征与 j 的 memory 处于同一"质心对齐"坐标系**，RoPE 空间对应成立，且语义严格是 SAM2 原生的"同一对象在另一观察中的状态"
3. 对齐 crop 同时天然解决跨 tile 尺度差异（同尺度 crop）

**memory 组装**（替换 `_prepare_memory_conditioned_features` 的选择逻辑，`GeoSAM2Base(SAM2Base)` 新方法 `_prepare_graph_conditioned_features`）：

```python
def _prepare_graph_conditioned_features(self, curr_feats, curr_pos, entries: List[MemoryEntry]):
    spatial_mem, spatial_pos = [], []
    ptr_tokens, ptr_pos = [], []                    # 所有 obj_ptr 统一拼在
    for e in entries:                               # memory 序列的最尾部
        mem = e.maskmem_features.flatten(2).permute(2,0,1)          # (4096,B,64)
        pos = e.maskmem_pos_enc.flatten(2).permute(2,0,1)
        pos = pos + self.geo_pe(Δx_ij, Δy_ij)          # 2D GeoPE，见下
        spatial_mem.append(mem); spatial_pos.append(pos)
        toks = split_ptr(e.obj_ptr, C // mem_dim)      # 每指针 4 个 64 维 token
        ptr_tokens.append(toks)
        ptr_pos.append(self.geo_pe_ptr(log d_ij).expand(len(toks), B, mem_dim))
    memory = cat(spatial_mem + ptr_tokens, dim=0)      # 空间记忆在前、指针连续在尾
    memory_pos = cat(spatial_pos + ptr_pos, dim=0)
    n_ptr = sum(len(t) for t in ptr_tokens)
    return self.memory_attention(curr=curr_feats, curr_pos=curr_pos,
                                 memory=memory, memory_pos=memory_pos,
                                 num_obj_ptr_tokens=n_ptr)  # 原生接口，零改动
    # 无邻居可达时：复刻原生首帧行为（sam2_base.py:651-657），
    # curr += no_mem_embed 后直接进 SAM 头，不构造 memory token
```

> 注：指针 token 必须连续排列在序列**末尾**——`RoPEAttention` 只豁免最后
> `num_obj_ptr_tokens` 个 key 的 RoPE（memory_attention.py `num_k_exclude_rope`），
> 交错的排法会让指针被错误旋转、空间记忆尾部被错误豁免。

**2D GeoPE（替代 `maskmem_tpos_enc` 时间 PE）**：

```
PE_ij = MLP([Fourier(Δx/W, Δy/H), sin θ, cos θ, log d, log(s_j/s_i)])  →  64 维（mem_dim）
```

`Δ` 为全局像素坐标差；`maskmem_tpos_enc` 参数保留不加载（消融时可用"仅时间 PE + 伪顺序"作为对照）。

**解码**：memory 条件化特征 → `_forward_sam_heads(point_inputs=box(B_i 局部坐标 → 两点 label 2/3), mask_inputs=None)`。**v1 不喂第一遍 mask 作为 dense prompt**（避免 decoder 平凡复制第一遍结果、掩盖 memory 贡献）；mask prompt 作为消融轴。

**全程冻结**：encoder / MemoryAttention / MaskDecoder / memory_encoder 参数全部加载预训练权重且 `requires_grad=False`。第二遍是 **training-free memory 读取**——这是方法主张的一部分（呼应 SAM2Long/SAMURAI 的 training-free memory 改造传统）。

### 3.6 融合与全局拼接（`gcgm/stitch/`）

- **类别 posterior 融合**：`c_final = Σ_j w_j · c_j`，`w_j = iou_j · P_corr(i,j)`（j 含自身），改善 cross-tile class consistency
- **mask 选取**：E_corr 连通分量内取"最佳观察"（精修后 mask + 最低 border_ratio 优先）投影到全局画布；分量间重叠用得分仲裁
- 全图 AP 评测用 stitching 后的全局实例 vs 全图 GT（不是 patch AP）

### 3.7 评测体系（`gcgm/evaluation/`，M0 先行建设）

| 指标 | 定义 | 目的 |
|---|---|---|
| patch AP / 全图 AP | COCO bbox+segm，patch 级与拼接后全图级 | 主指标 |
| AP_boundary | 只统计与 tile 边界带相交的 GT 实例的 AP | 核心诊断 |
| DuplicateRate | 同一 GT 被 ≥2 个最终实例命中 / GT 数 | 去重质量 |
| CrossTileConsistency | 同一 GT 各观察的 mask IoU 与类别一致率 | 类别融合效果 |
| E_corr P/R | 对自动 correspondence GT | 图质量单独归因 |
| 扫描顺序敏感性 | raster / reverse / snake / random 四种遍历下全图 AP 方差 | 顺序无关主张 |
| 成本 | latency / GPU 峰值内存 / 每实例精修 FLOPs | 对比 Remote SAMsing（1.94 Gpx ≈ 20h@4090） |

---

## 4. 工程结构

```
gcgm/
├── tiling/        # tile_generator.py, geo_transform.py, isaid_prep.py（overlap tile + global_id GT）
├── models/
│   ├── sam2_backbone.py        # SAM2BackboneWrapper（forward_image 封装 + 特征缓存）
│   ├── feature_adapter.py      # 三层 FPN → 5 级 mmdet 金字塔
│   ├── anchor_prompter.py      # RSPrompterAnchorRoIPromptHead/MaskHead 移植（SAM2 decoder 版）
│   ├── geo_base.py             # GeoSAM2Base：_prepare_graph_conditioned_features + GeoPE
│   └── refiner.py              # GeoSAM2Refiner：对齐 crop、触发判定、第二遍编排
├── graph/         # node_builder.py, corr_builder.py（gating+打分+匈牙利）, recon.py（Union-Find）
├── memory/        # bank.py（MemoryEntry 存取 + admission）, geo_pe.py
├── stitch/        # posterior_fusion.py, global_stitcher.py
├── evaluation/    # 全部诊断指标 + 扫描顺序套件
└── configs/       # mmdet 格式：gcgm_anchor_isaid.py（P0）、后续阶段开关化
```

原创代码集中在 4 个文件（`geo_base.py / refiner.py / corr_builder.py / bank.py`），其余最大化复用：RPN/RoI/NMS/匈牙利/COCO 评测 ← mmdet；memory 编解码与 attention ← sam2；tiling 参考 sahi/sam-mosaic；切片与合并基线 ← sam-mosaic 机制重实现。

依赖：`sam2`（pip，torch≥2.5.1）、`mmdet/mmengine`（RSPrompter 同代版本）、`torch_geometric`（M4 才用）、`rasterio`、`scipy`。

---

## 5. 训练与运行策略（分级）

| 阶段 | 训练什么 | 冻结什么 | 数据 |
|---|---|---|---|
| P0（M1） | adapter FPN、RPN、bbox head、point_emb（可选联合微调 SAM2 decoder，对照组） | Hiera encoder、SAM2 prompt encoder/decoder（主设定）、MemoryAttention | iSAID tile 级标准监督 |
| M2 | （可选）E_corr MLP 打分器 | — | 自动 correspondence GT |
| M3 | **无训练**（training-free 第二遍） | 全部 | — |
| M4+（后手） | GeoPE 的 MLP、（必要时）MemoryAttention LoRA | 其余 | 边界实例加权采样 |

## 6. 里程碑与 Gate（承接评审收敛路线，落到代码）

- **M0（~2 周）**：iSAID 重切 tile + GT 管线；评测体系全量跑通 naive baseline（逐 tile + NMS）。Gate：全图级指标可复现输出
- **M1（2–4 周）**：P0 训练完成。**G1**：patch segm AP 与 RSPrompter(SAM-vit-h) 在同协议下持平（±1–2 点）
- **M2（~2 周）**：E_corr v1 + post-hoc merge 基线（我们自己的"Remote SAMsing 等价物"，含 learned 特征）。**G2**：边界实例 correspondence recall ≥ 0.8
- **M3（3–5 周）**：GeoSAM2Refiner 全链路。**G3（决定性）**：AP_boundary 与全图 AP > post-hoc merge，四向扫描 AP 方差显著小于伪视频顺序 SAM2 基线 → 最小可发表故事成立
- **M4（2–4 周，条件启动）**：E_spa KNN(k=8–16) → 1 层 TransformerConv → context tokens 追加进 memory 序列尾部（复用 `num_obj_ptr_tokens` 通道，Identity/Context 双记忆消融）
- **M5（3–4 周）**：超大图 demo + 成本报告 + 全消融矩阵 + 论文

消融矩阵（M3/M4 自动形成）：`+E_corr memory`、`+对齐 crop（vs tile 级 memory）`、`+GeoPE（vs 时间 PE）`、`+box prompt（vs +mask prompt）`、`+posterior 融合`、`identity/context 分流 vs 单 bank`、`vs 伪视频顺序`、`vs Remote SAMsing 式 merge`。

## 7. 风险与预案

| 风险 | 信号 | 预案 |
|---|---|---|
| memory 空间错位 | M3 中 cross-attention 可视化乱、精修 mask 漂移 | 对齐 crop 是主设定已内置；诊断工具先行；退一步做平移搜索对齐 |
| training-free 精修无收益 | G3 失败但 G2 通过 | ① 检查 admission/检索质量 → ② LoRA 微调 MemoryAttention（`training/model/sam2.py` 管线改造，边界实例加权）→ ③ 退守 correspondence 质量 + 类别一致性故事 |
| E_corr 召回不足 | G2 失败 | 加特征（mask IoU、多尺度）、升 learned scorer——GT 免费迭代成本低 |
| SAM2 decoder 冻结导致 P0 掉点 | G1 失败 | 解冻 decoder（RSPrompter release 配置即如此）；仍不行查 adapter |
| memory 显存 | OOM | bf16 + CPU offload（原生支持）；top-k 限 2；分批精修 |
| 撞车 | 每两月查新 | M3 后全面查新再定 framing |

## 8. 论文最小故事（G3 通过即锁定）

> 将 SAM2 的时序记忆推广为**图条件化地理空间记忆（GCGM）**：跨窗同一实例的对应关系（E_corr）决定 memory 的写入与读取，邻居观察在对齐坐标系中通过 SAM2 原生 MemoryAttention 修复边界截断实例——training-free、顺序无关，并在 boundary AP / duplicate rate / 扫描顺序不变性上系统超过 post-hoc merge（Remote SAMsing 机制）。

---

## 附：与前期报告的差异（本次源码调研带来的修订）

1. **新增空间对齐设计**：第二遍改为"质心对齐 crop + memory 现算"，这是 RoPE cross-attention（`memory_attention.py:66-81`）成立的前提，原报告未覆盖
2. **memory 注入点具体化**：确认只需替换 `_prepare_memory_conditioned_features` 内 `to_cat_memory` 的组装（`sam2_base.py:570-648`），MemoryAttention 零改动；context tokens 走 `num_obj_ptr_tokens` 尾部通道
3. **RSPrompter 移植成本下调**：SAM2 原生三层 FPN 使 RSFeatureAggregator 可以整个省掉，只保留 RSSimpleFPN 等价物 + `point_emb` 头移植
4. **P0 图像模式有官方开关**（`num_maskmem=0`，`sam2_base.py:515`），不需要 hack
5. **第二遍不喂第一遍 mask 作为 dense prompt**（避免平凡解），改为 box prompt；mask prompt 降级为消融
6. **RSPrompter decoder_freeze 事实修正**：release 配置 decoder 可训（`_base_/rsprompter_anchor.py:60`），P0 需保留"冻/不冻 decoder"对照
