"""Evaluate a trained model on the test split with per-class thresholds.

Reports per-class precision/recall/F1, weighted-average F1 (the paper's
headline metric), accuracy on kept (classified) images, and rejection rate.

Usage
-----
python scripts/evaluate.py --config configs/train.ini \
    --model models/run/best_state.pth --thresholds models/run/thresholds.npy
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
from phylo_cnn.evaluate import predict_probs, evaluate_with_thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--out-json", default=None,
                        help="Optional path to write results as JSON")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train import load_config
    cfg = load_config(args.config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_x, le = stratified_split(
        cfg["dataset"]["path"], split=cfg["dataset"]["split"],
        max_per_class=cfg["dataset"]["max_per_class"],
        exclude=cfg["dataset"]["exclude"],
        random_seed=cfg["dataset"]["random_seed"])
    test_y = le.transform([p.parent.name for p in test_x])

    _, eval_transform = get_transforms(
        augmentations=[], img_shape=cfg["image"]["shape"],
        border=cfg["image"]["border"])
    _, _, test_loader = make_loaders([], [], [], [],
                                     test_x=test_x, test_y=test_y,
                                     eval_transform=eval_transform,
                                     batch_size=cfg["image"]["batch_size"],
                                     num_workers=cfg["image"]["num_workers"])

    net = PhyloNet(name=cfg["model"]["network"], num_classes=len(le.classes_),
                   head=cfg["model"]["head"], weights=None)
    net.load_state_dict(torch.load(args.model, map_location=device))
    net.to(device)

    probs, labels = predict_probs(net, test_loader, device)
    thresholds = np.load(args.thresholds)
    results = evaluate_with_thresholds(probs, labels, thresholds, le.classes_)

    print(results["report"])
    print(f"Weighted-average F1: {results['weighted_f1']:.4f}")
    print(f"Accuracy (kept images): {results['accuracy_kept']:.4f}")
    print(f"Rejection rate: {results['rejection_rate']:.4f} "
          f"({results['total'] - results['kept']}/{results['total']} rejected)")

    if args.out_json:
        out = {k: v for k, v in results.items() if k != "confusion_matrix"}
        out["confusion_matrix"] = results["confusion_matrix"].tolist()
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"[INFO] Results written to {args.out_json}")


if __name__ == "__main__":
    main()