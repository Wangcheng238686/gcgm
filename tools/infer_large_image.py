"""Single large-image inference CLI (two-pass pipeline).

Usage (GPU box):
    python tools/infer_large_image.py BIGIMG.png \
        --detector-config configs/gcgm_anchor_isaid.py \
        --detector-ckpt CKPT.pth \
        --pipeline-config configs/pipeline_default.yaml \
        --out results/ --save-labelmap
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser(description="GCGM large-image inference")
    p.add_argument("image", help="path to the large image (png/jpg/tif)")
    p.add_argument("--detector-config", default="configs/gcgm_anchor_isaid.py")
    p.add_argument("--detector-ckpt", required=True)
    p.add_argument("--pipeline-config", default="configs/pipeline_default.yaml")
    p.add_argument("--mode", choices=["refine", "posthoc"], default=None,
                   help="override pipeline mode")
    p.add_argument("--traversal", default=None,
                   help="override pass-1 traversal order")
    p.add_argument("--out", default="gcgm_out",
                   help="output directory")
    p.add_argument("--save-labelmap", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    import numpy as np
    from PIL import Image

    from gcgm.models.geo_base import GeoSAM2Base
    from gcgm.models.refiner import GeoSAM2Refiner, RefinerConfig
    from gcgm.pipeline.full_pipeline import GCGMPipeline
    from gcgm.stitch.global_stitcher import instances_to_label_map
    from gcgm.tools_lib.detect_fn import make_mmdet_detect_fn
    from gcgm.tools_lib.full_eval import _load_yaml
    from gcgm.tools_lib.pipeline_cfg import build_pipeline_config, build_scorer

    pcfg = _load_yaml(args.pipeline_config)
    device = pcfg.get("device", "cuda")
    detect_fn = make_mmdet_detect_fn(args.detector_config, args.detector_ckpt,
                                     device=device)

    refiner = None
    mode = args.mode or pcfg.get("mode", "refine")
    if mode == "refine":
        geo = GeoSAM2Base.build(
            config_file=pcfg.get("sam2_cfg_file",
                                 "configs/sam2.1/sam2.1_hiera_b+.yaml"),
            ckpt_path=pcfg.get("sam2_ckpt"), device=device)
        refiner = GeoSAM2Refiner(geo, RefinerConfig(
            crop_size=pcfg.get("crop_size", 1024),
            top_k=pcfg.get("top_k", 2),
            min_edge_p=pcfg.get("min_edge_p", 0.5),
            trigger_border_ratio=pcfg.get("trigger_border_ratio", 0.05),
            trigger_edge_p=pcfg.get("trigger_edge_p", 0.5),
            use_obj_ptr=bool(pcfg.get("use_obj_ptr", True)),
            device=device))

    cfg = build_pipeline_config(pcfg, mode_override=args.mode,
                                traversal_override=args.traversal)
    pipe = GCGMPipeline(detect_fn, refiner=refiner,
                        scorer=build_scorer(pcfg.get("corr_scorer")),
                        cfg=cfg)

    img = np.asarray(Image.open(args.image).convert("RGB"))
    res = pipe.run(img, progress=True)

    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    records = [{
        "inst_id": i.inst_id, "cls_id": i.cls_id,
        "cls_prob": round(i.cls_prob, 4), "score": round(i.score, 4),
        "bbox": [round(v, 2) for v in i.frag.global_bbox],
        "refined": bool(i.refined), "source_nid": i.source_nid,
    } for i in res.instances]
    with open(os.path.join(args.out, f"{name}_instances.json"), "w",
              encoding="utf-8") as f:
        json.dump({"stats": res.stats, "instances": records}, f,
                  indent=2, ensure_ascii=False)
    if args.save_labelmap:
        lab = instances_to_label_map(res.instances, img.shape[:2])
        np.save(os.path.join(args.out, f"{name}_labelmap.npy"), lab)
    print(json.dumps(res.stats, indent=2))


if __name__ == "__main__":
    main()
