"""Sample a subset of the labeled phytoplankton dataset.

The labeled dataset (Kraft et al. 2022) is a directory tree where each
sub-directory is a taxonomic class containing .png images, e.g.:

    labeled_20201020/
        akanthocera/
            image_0001.png
            ...
        ...

This script performs a stratified split (default 60/20/20 train/val/test)
and writes a manifest CSV listing each image, its class, and its split.
Optionally it copies the selected files into a new directory tree
(--copy-to) so a small subset can be studied quickly.

Examples
--------
# Just write the manifest for the full dataset:
python scripts/sample_dataset.py --dataset <labeled_dir> --out manifests/full.csv

# Small subset for a quick study (max 100 images per class, copy files):
python scripts/sample_dataset.py --dataset <labeled_dir> --max-per-class 100 \
    --out manifests/subset.csv --copy-to data/subset
"""

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phylo_cnn.data import list_class_dirs, stratified_split


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                        help="Root of the labeled dataset (class sub-directories)")
    parser.add_argument("--out", required=True,
                        help="Path to write the manifest CSV")
    parser.add_argument("--split", type=float, nargs=3, default=[0.6, 0.2, 0.2],
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="Split fractions (default 0.6 0.2 0.2)")
    parser.add_argument("--max-per-class", type=int, default=None,
                        help="Cap images sampled per class (quick study)")
    parser.add_argument("--exclude", nargs="*", default=None,
                        help="Class directory names to exclude")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--copy-to", default=None,
                        help="If set, copy selected images into this directory "
                             "tree (class sub-directories)")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")

    train_x, val_x, test_x, le = stratified_split(
        dataset, split=tuple(args.split), max_per_class=args.max_per_class,
        exclude=args.exclude, random_seed=args.random_seed)

    rows = []
    for split_name, paths in (("train", train_x), ("val", val_x),
                              ("test", test_x)):
        for p in paths:
            rows.append({"path": str(p), "class": p.parent.name,
                         "label": int(le.transform([p.parent.name])[0]),
                         "split": split_name})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "class", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for r in rows:
        counts[(r["class"], r["split"])] = counts.get((r["class"], r["split"]), 0) + 1
    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"  train: {len(train_x)}, val: {len(val_x)}, test: {len(test_x)}")
    print(f"  classes: {len(le.classes_)}")

    if args.copy_to:
        dest_root = Path(args.copy_to)
        n_copied = 0
        for r in rows:
            src = Path(r["path"])
            dst = dest_root / r["class"] / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n_copied += 1
        print(f"Copied {n_copied} images to {dest_root}")


if __name__ == "__main__":
    main()