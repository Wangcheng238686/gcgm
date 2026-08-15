"""GCGM training entry (mmdet/mmengine).

Usage (GPU box, gcgm conda env):
    python tools/train.py configs/gcgm_anchor_isaid.py [--work-dir DIR]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser(description="Train GCGM pass-1 detector")
    p.add_argument("config", help="train config path")
    p.add_argument("--work-dir", default=None, help="override work dir")
    p.add_argument("--resume", default=None, help="checkpoint to resume from")
    return p.parse_args()


def main():
    from mmengine.config import Config
    from mmengine.runner import Runner

    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.work_dir:
        cfg.work_dir = args.work_dir
    if args.resume:
        cfg.resume = True
        cfg.load_from = args.resume
    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()
