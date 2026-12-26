"""Estimate per-class decision thresholds on the validation set.

Loads a trained model, runs inference on the validation split, and finds
the per-class threshold maximizing F1 (with ln(1.3) logit smoothing per
Kraft et al. 2022). Saves thresholds to a .npy file for use by evaluate.py.

Usage
-----
python scripts/estimate_thresholds.py --config configs/train.ini \
    --model models/run/best_state.pth --out models/run/thresholds.npy
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phylo_cnn.data import stratified_split, make_loaders
from phylo_cnn.image import get_transforms
from phylo_cnn.network import PhyloNet
from phylo_cnn.evaluate import predict_probs, find_thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True, help="Path to model state .pth")
    parser.add_argument("--out", required=True, help="Output .npy for thresholds")
    parser.add_argument("--num-candidates", type=int, default=100)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train import load_config
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, val_x, _, le = stratified_split(
        cfg["dataset"]["path"], split=cfg["dataset"]["split"],
        max_per_class=cfg["dataset"]["max_per_class"],
        exclude=cfg["dataset"]["exclude"],
        random_seed=cfg["dataset"]["random_seed"])
    val_y = le.transform([p.parent.name for p in val_x])

    _, eval_transform = get_transforms(
        augmentations=[], img_shape=cfg["image"]["shape"],
        border=cfg["image"]["border"])
    _, val_loader, _ = make_loaders([], [], val_x, val_y,
                                    eval_transform=eval_transform,
                                    batch_size=cfg["image"]["batch_size"],
                                    num_workers=cfg["image"]["num_workers"])

    net = PhyloNet(name=cfg["model"]["network"], num_classes=len(le.classes_),
                   head=cfg["model"]["head"], weights=None)
    net.load_state_dict(torch.load(args.model, map_location=device))
    net.to(device)

    probs, labels = predict_probs(net, val_loader, device)
    thresholds = find_thresholds(probs, labels, len(le.classes_),
                                 num_candidates=args.num_candidates)
    np.save(args.out, thresholds)
    print(f"[INFO] Saved {len(thresholds)} thresholds to {args.out}")
    for c, t in zip(le.classes_, thresholds):
        print(f"  {c}: {t:.4f}")


if __name__ == "__main__":
    main()