"""GCGM test entry.

Two modes:
  --mode patch    standard mmdet CocoMetric evaluation on tile patches
  --mode full     full two-pass pipeline over original large images, then
                  full-image COCO eval + diagnostic metrics (duplicate rate,
                  correspondence P/R, cross-tile consistency)

Usage:
    python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode patch
    python tools/test.py configs/gcgm_anchor_isaid.py CKPT --mode full \
        --pipeline-config configs/pipeline_default.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser(description="Test GCGM")
    p.add_argument("config")
    p.add_argument("checkpoint")
    p.add_argument("--mode", choices=["patch", "full"], default="patch")
    p.add_argument("--pipeline-config",
                   default="configs/pipeline_default.yaml")
    p.add_argument("--out", default=None, help="output json for predictions")
    p.add_argument("--show-dir", default=None)
    return p.parse_args()


def run_patch(args):
    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(args.config)
    cfg.load_from = args.checkpoint
    if args.out:
        cfg.test_evaluator = dict(
            type="CocoMetric", metric=["bbox", "segm"], format_only=True,
            outfile_prefix=os.path.splitext(args.out)[0])
    if args.show_dir:
        cfg.default_hooks.visualization = dict(
            type="DetVisualizationHook", draw=True, show=False,
            out_dir=args.show_dir)
    runner = Runner.from_cfg(cfg)
    runner.test()


def run_full(args):
    from gcgm.tools_lib.full_eval import run_full_image_eval

    run_full_image_eval(detector_cfg=args.config,
                        detector_ckpt=args.checkpoint,
                        pipeline_cfg=args.pipeline_config,
                        out=args.out)


def main():
    args = parse_args()
    if args.mode == "patch":
        run_patch(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
