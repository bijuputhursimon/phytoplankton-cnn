"""Dataset handling: stratified splitting, oversampling, and DataLoaders.

Follows Kraft et al. (2022):
    * Stratified 60/20/20 train/val/test split (per class).
    * Random oversampling of the training set so every class has at least
      `oversample_until` images (100 in the paper).
    * No class weights in the loss function (deliberate, for generalizability).
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder


def list_class_dirs(dataset, exclude=None):
    """Return sorted list of class sub-directories containing .png files."""
    exclude = set(exclude or [])
    dirs = []
    for d in sorted(Path(dataset).iterdir()):
        if d.is_dir() and d.name not in exclude:
            if any(d.glob("*.png")):
                dirs.append(d)
    return dirs


def stratified_split(dataset, split=(0.6, 0.2, 0.2), max_per_class=None,
                     exclude=None, random_seed=42):
    """Stratified split of a class-directory dataset into train/val/test.

    Parameters
    ----------
    dataset : path
        Root directory with one sub-directory per class of .png images.
    split : tuple of float
        Fractions for train, validation, test (must sum to 1).
    max_per_class : int or None
        Cap the number of images sampled per class (for quick studies).
    exclude : list of str
        Class directory names to skip.
    random_seed : int
        Seed for shuffling.

    Returns
    -------
    (train_x, val_x, test_x, le) : lists of Paths and fitted LabelEncoder
    """
    if abs(sum(split) - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {split}")
    rng = random.Random(random_seed)
    train_x, val_x, test_x = [], [], []
    for class_dir in list_class_dirs(dataset, exclude):
        paths = sorted(class_dir.glob("*.png"))
        if not paths:
            continue
        if max_per_class and len(paths) > max_per_class:
            paths = rng.sample(paths, max_per_class)
        else:
            paths = list(paths)
            rng.shuffle(paths)
        n = len(paths)
        train_stop = int(round(n * split[0]))
        val_stop = train_stop + int(round(n * split[1]))
        train_x.extend(paths[:train_stop])
        val_x.extend(paths[train_stop:val_stop])
        test_x.extend(paths[val_stop:])
    rng.shuffle(train_x)
    rng.shuffle(val_x)
    rng.shuffle(test_x)
    le = LabelEncoder()
    le.fit([p.parent.name for p in train_x])
    return train_x, val_x, test_x, le


def oversample(train_x, train_y, until=100, random_seed=42):
    """Random oversampling so each class has at least `until` images."""
    rng = random.Random(random_seed)
    by_class = {}
    for x, y in zip(train_x, train_y):
        by_class.setdefault(y, []).append(x)
    over_x, over_y = [], []
    for y, xs in by_class.items():
        if len(xs) >= until:
            continue
        while len(xs) < until:
            xs.append(rng.choice(xs))
        over_x.extend(xs)
        over_y.extend([y] * len(xs))
    return over_x, over_y


class ImageDataset(Dataset):
    """PyTorch dataset reading PNG images from disk."""

    def __init__(self, paths, labels=None, transform=None, num_chans=3):
        self.paths = list(paths)
        self.labels = labels
        self.transform = transform
        self.num_chans = num_chans

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        if self.num_chans == 3:
            img = cv2.imread(str(path))
            if img is None:
                raise IOError(f"Could not read image: {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            img = np.expand_dims(img, axis=2)
        if self.transform:
            img = self.transform(img)
        img = torch.from_numpy(img.astype(np.float32))
        if self.labels is not None:
            return img, int(self.labels[idx])
        return img, str(path)


def make_loaders(train_x, train_y, val_x, val_y, test_x=None, test_y=None,
                 train_transform=None, eval_transform=None, batch_size=64,
                 num_workers=0):
    """Create train/val/test DataLoaders."""
    train_loader = None
    if len(train_x) > 0:
        train_data = ImageDataset(train_x, train_y, train_transform)
        train_loader = DataLoader(train_data, batch_size, shuffle=True,
                                  num_workers=num_workers)
    val_loader = None
    if len(val_x) > 0:
        val_data = ImageDataset(val_x, val_y, eval_transform)
        val_loader = DataLoader(val_data, batch_size, num_workers=num_workers)
    test_loader = None
    if test_x is not None:
        test_data = ImageDataset(test_x, test_y, eval_transform)
        test_loader = DataLoader(test_data, batch_size, num_workers=num_workers)
    return train_loader, val_loader, test_loader