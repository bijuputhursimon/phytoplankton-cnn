"""Train the phytoplankton CNN following Kraft et al. (2022).

Usage
-----
python scripts/train.py --config configs/train.ini

The config file (INI) has sections: [dataset], [model], [image], [train],
[lr_schedule]. See configs/train.ini for defaults.
"""

import argparse
import configparser
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phylo_cnn.data import stratified_split, oversample, make_loaders
from phylo_cnn.image import get_transforms
from phylo_cnn.network import PhyloNet, build_optimizer, LRSchedule
from phylo_cnn.train import train


def load_config(path):
    cp = configparser.ConfigParser()
    cp.read(path)
    cfg = {
        "dataset": {
            "path": cp.get("dataset", "path"),
            "split": [float(x) for x in cp.get("dataset", "split").split(",")],
            "max_per_class": cp.getint("dataset", "max_per_class", fallback=None),
            "exclude": cp.get("dataset", "exclude", fallback="").split(),
            "random_seed": cp.getint("dataset", "random_seed", fallback=42),
            "oversample_until": cp.getint("dataset", "oversample_until",
                                          fallback=100),
        },
        "model": {
            "network": cp.get("model", "network", fallback="resnet18"),
            "weights": cp.get("model", "weights", fallback="DEFAULT"),
            "head": [int(x) for x in cp.get("model", "head",
                                            fallback="256,128").split(",")],
        },
        "image": {
            "shape": tuple(int(x) for x in cp.get("image", "shape",
                                                  fallback="180,180").split(",")),
            "border": cp.get("image", "border", fallback="mode"),
            "zoom_range": [float(x) for x in cp.get("image", "zoom_range",
                                                    fallback="0.6,1.4").split(",")],
            "brightness_range": [float(x) for x in cp.get("image", "brightness_range",
                                                          fallback="0.95,1.1").split(",")],
            "max_rotation": cp.getfloat("image", "max_rotation", fallback=10.0),
            "batch_size": cp.getint("image", "batch_size", fallback=64),
            "num_workers": cp.getint("image", "num_workers", fallback=0),
        },
        "train": {
            "model_dir": cp.get("train", "model_dir", fallback="models/run"),
            "max_epochs": cp.getint("train", "max_epochs", fallback=100),
            "early_stop_patience": cp.getint("train", "early_stop_patience",
                                             fallback=12),
        },
        "lr_schedule": {
            "step_1": cp.getint("lr_schedule", "step_1", fallback=5),
            "step_2": cp.getint("lr_schedule", "step_2", fallback=15),
        },
    }
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to INI config")
    args = parser.parse_args()
    cfg = load_config(args.config)

    torch.manual_seed(cfg["dataset"]["random_seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Data
    train_x, val_x, test_x, le = stratified_split(
        cfg["dataset"]["path"], split=cfg["dataset"]["split"],
        max_per_class=cfg["dataset"]["max_per_class"],
        exclude=cfg["dataset"]["exclude"],
        random_seed=cfg["dataset"]["random_seed"])
    train_y = le.transform([p.parent.name for p in train_x])
    val_y = le.transform([p.parent.name for p in val_x])
    test_y = le.transform([p.parent.name for p in test_x])
    print(f"[INFO] Classes: {len(le.classes_)}, "
          f"train={len(train_x)}, val={len(val_x)}, test={len(test_x)}")

    # Oversample training set (paper: min 100 per class)
    until = cfg["dataset"]["oversample_until"]
    if until:
        train_x, train_y = oversample(train_x, train_y, until=until,
                                      random_seed=cfg["dataset"]["random_seed"])
        print(f"[INFO] After oversampling (min {until}/class): "
              f"train={len(train_x)}")

    train_transform, eval_transform = get_transforms(
        augmentations=["flip_horizontal", "flip_vertical", "translate",
                       "zoom", "rotate", "brightness"],
        img_shape=cfg["image"]["shape"], border=cfg["image"]["border"],
        zoom_range=cfg["image"]["zoom_range"],
        brightness_range=cfg["image"]["brightness_range"],
        max_rotation=cfg["image"]["max_rotation"])

    train_loader, val_loader, test_loader = make_loaders(
        train_x, train_y, val_x, val_y, test_x, test_y,
        train_transform=train_transform, eval_transform=eval_transform,
        batch_size=cfg["image"]["batch_size"],
        num_workers=cfg["image"]["num_workers"])

    # Model
    net = PhyloNet(name=cfg["model"]["network"], num_classes=len(le.classes_),
                   head=cfg["model"]["head"], weights=cfg["model"]["weights"])
    net.to(device)
    optimizer = build_optimizer(net, lr=0.01)
    schedule = LRSchedule(net, optimizer,
                          step_1=cfg["lr_schedule"]["step_1"],
                          step_2=cfg["lr_schedule"]["step_2"])

    # Train
    best_state = train(net, train_loader, val_loader, optimizer, device,
                       model_dir=cfg["train"]["model_dir"],
                       max_epochs=cfg["train"]["max_epochs"],
                       early_stop_patience=cfg["train"]["early_stop_patience"],
                       lr_schedule=schedule)

    # Save class names alongside the model
    model_dir = Path(cfg["train"]["model_dir"])
    with open(model_dir / "classes.json", "w") as fh:
        json.dump(list(le.classes_), fh, indent=2)
    print(f"[INFO] Done. Best state: {best_state}")


if __name__ == "__main__":
    main()