"""Train the E_corr edge scorer (CorrMLP) on automatically generated
correspondence GT.

Input: a .npz produced by the dataset prep (out of scope here) containing
  feats:   [N, 7] pair feature vectors (gcgm.graph.scoring.pair_features)
  labels:  [N]   1 = same global instance, 0 = different

Usage:
    python tools/train_corr_scorer.py --pairs corr_pairs.npz \
        --out ckpts/corr_mlp.pt --epochs 20
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser(description="Train E_corr scorer")
    p.add_argument("--pairs", required=True, help=".npz with feats/labels")
    p.add_argument("--out", default="ckpts/corr_mlp.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    return p.parse_args()


def main():
    import numpy as np
    import torch
    import torch.nn as nn

    from gcgm.graph.scoring import CorrMLP, N_FEATURES

    args = parse_args()
    data = np.load(args.pairs)
    feats = torch.as_tensor(data["feats"], dtype=torch.float32)
    labels = torch.as_tensor(data["labels"], dtype=torch.float32)
    assert feats.shape[1] == N_FEATURES, feats.shape
    n = len(feats)
    perm = torch.randperm(n)
    n_val = max(1, int(n * args.val_frac))
    val_i, tr_i = perm[:n_val], perm[n_val:]

    scorer = CorrMLP.make(device="cpu")
    module = scorer.module
    module.train()
    opt = torch.optim.Adam(module.parameters(), lr=args.lr)
    bce = nn.BCELoss()
    for ep in range(args.epochs):
        module.train()
        tot = 0.0
        for k in range(0, len(tr_i), args.batch):
            idx = tr_i[k:k + args.batch]
            p = module(feats[idx])
            loss = bce(p, labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        module.eval()
        with torch.no_grad():
            vp = (module(feats[val_i]) > 0.5).float()
            acc = float((vp == labels[val_i]).float().mean())
        print(f"epoch {ep + 1}/{args.epochs} train_loss={tot / len(tr_i):.4f} "
              f"val_acc={acc:.4f}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"state_dict": module.state_dict(),
                "n_features": N_FEATURES}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
