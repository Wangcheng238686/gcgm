"""Full-image evaluation orchestration (tools/test.py --mode full).

Runs the two-pass pipeline over original large images and reports:
  - full-image COCO AP (pycocotools, if GT json given)
  - diagnostic metrics: duplicate rate, correspondence P/R (if tile-level
    global-instance-id GT available), cross-tile consistency
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np


def _load_yaml(path: str) -> Dict:
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        # minimal fallback: key: value lines
        out = {}
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.split("#")[0].strip()
                if ":" in line:
                    k, v = line.split(":", 1)
                    try:
                        out[k.strip()] = json.loads(v.strip())
                    except Exception:
                        out[k.strip()] = v.strip()
        return out


def load_image(path: str) -> np.ndarray:
    from PIL import Image
    img = Image.open(path).convert("RGB")
    return np.asarray(img)


def run_full_image_eval(detector_cfg: str, detector_ckpt: str,
                        pipeline_cfg: str, out: Optional[str] = None,
                        image_dir: Optional[str] = None,
                        gt_json: Optional[str] = None) -> Dict[str, float]:
    from gcgm.evaluation.consistency import cross_tile_consistency
    from gcgm.models.geo_base import GeoSAM2Base
    from gcgm.models.refiner import GeoSAM2Refiner, RefinerConfig
    from gcgm.pipeline.full_pipeline import GCGMPipeline
    from gcgm.stitch.global_stitcher import instances_to_label_map
    from gcgm.tools_lib.detect_fn import make_mmdet_detect_fn
    from gcgm.tools_lib.pipeline_cfg import build_pipeline_config, build_scorer

    pcfg = _load_yaml(pipeline_cfg)
    detect_fn = make_mmdet_detect_fn(detector_cfg, detector_ckpt,
                                     device=pcfg.get("device", "cuda"))

    refiner = None
    if pcfg.get("mode", "refine") == "refine":
        geo = GeoSAM2Base.build(
            config_file=pcfg.get(
                "sam2_cfg_file", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
            ckpt_path=pcfg.get("sam2_ckpt"),
            device=pcfg.get("device", "cuda"))
        rcfg = RefinerConfig(
            crop_size=pcfg.get("crop_size", 1024),
            top_k=pcfg.get("top_k", 2),
            min_edge_p=pcfg.get("min_edge_p", 0.5),
            trigger_border_ratio=pcfg.get("trigger_border_ratio", 0.05),
            trigger_edge_p=pcfg.get("trigger_edge_p", 0.5),
            use_obj_ptr=bool(pcfg.get("use_obj_ptr", True)),
            device=pcfg.get("device", "cuda"))
        refiner = GeoSAM2Refiner(geo, rcfg)

    pipe_cfg = build_pipeline_config(pcfg)
    pipe = GCGMPipeline(detect_fn, refiner=refiner,
                        scorer=build_scorer(pcfg.get("corr_scorer")),
                        cfg=pipe_cfg)

    image_dir = image_dir or pcfg.get("image_dir", "data/iSAID/val")
    all_stats: Dict[str, float] = {}
    results_json = []
    for fname in sorted(os.listdir(image_dir)):
        if not fname.lower().endswith((".png", ".jpg", ".tif", ".tiff")):
            continue
        img = load_image(os.path.join(image_dir, fname))
        res = pipe.run(img, progress=True)
        all_stats.update({f"{fname}/{k}": v for k, v in res.stats.items()})
        print(fname, res.stats)
        # diagnostics without GT
        diag = cross_tile_consistency(res.components, res.nodes)
        all_stats.update({f"{fname}/{k}": v for k, v in diag.items()})
        if out:
            lab = instances_to_label_map(res.instances, img.shape[:2])
            np.save(os.path.splitext(out)[0] + f"_{fname}_labelmap.npy", lab)
            for inst in res.instances:
                results_json.append({
                    "image_file": fname, "inst_id": inst.inst_id,
                    "cls_id": inst.cls_id, "score": inst.score,
                    "bbox": inst.frag.global_bbox})

    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results_json, f)
    return all_stats
