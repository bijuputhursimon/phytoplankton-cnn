# Phytoplankton CNN — Kraft et al. (2022) Reproduction

Implementation of the phytoplankton identification approach from:

> Kraft, B., Batson, J., Sweeny, K., & Irwin, A. J. (2022). *Towards
> operational phytoplankton recognition with automated high-throughput
> imaging, near-real-time data processing, and convolutional neural
> networks.* Frontiers in Marine Science, 9, 867695.
> https://doi.org/10.3389/fmars.2022.867695

## Method summary

- **Model**: pre-trained ResNet-18 (ImageNet weights) with the final FC
  layer replaced by a new 3-layer linear head (256 → 128 → num_classes),
  initialized U(−√k, √k) with k = 1/in_features.
- **Preprocessing**: resize to 180×180 preserving aspect ratio, pad the
  longer side with the mode (most frequent) pixel value, min-max normalize
  to [0, 1], grayscale replicated to 3 channels.
- **Class imbalance**: random oversampling so each class has ≥ 100
  training images; no class weights in the loss.
- **Augmentations** (train only): horizontal/vertical flip, translate,
  zoom 0.6–1.4, rotation ±10°, brightness 0.95–1.1.
- **Training**: cross-entropy, Adam, 3-step LR schedule
  (head-only lr=0.01 → +last conv lr=0.001/head 0.005 → all layers
  0.0025/0.001/0.0001), early stopping on validation loss (patience 12).
- **Probability filtering**: softmax(logits × ln(1.3)); per-class
  thresholds chosen on the validation set by max F1.
- **Evaluation**: per-class precision/recall/F1 and weighted-average F1.

## Project layout

```
phylo_cnn/
    image.py       # preprocessing + augmentation pipeline
    network.py     # ResNet-18 + custom head, 3-step LR schedule
    data.py        # stratified split, oversampling, DataLoaders
    train.py       # training loop with early stopping
    evaluate.py    # ln(1.3) smoothing, thresholds, metrics
scripts/
    sample_dataset.py       # sampling/splitting script for the labeled DB
    train.py                # training entry point
    estimate_thresholds.py  # per-class F1-max thresholds on validation
    evaluate.py             # test-set evaluation with thresholds
configs/
    train.ini         # hyperparameters for the quick study
```

## Dataset

The labeled dataset (Kraft et al. 2022, "Phytoplankton Image Dataset",
https://doi.org/10.25349/D95W2X) is a directory tree of 50 class
sub-directories with ~63k PNG images. Point `dataset.path` in the config
(or `--dataset` for the sampling script) at the `labeled_20201020`
directory.

## Usage

### 1. Sample a subset (quick study)

```bash
python scripts/sample_dataset.py \
    --dataset /path/to/labeled_20201020 \
    --max-per-class 100 \
    --out manifests/subset.csv
```

Writes a manifest CSV with path/class/label/split columns. Use
`--copy-to data/subset` to physically copy the selected images.

### 2. Train

```bash
python scripts/train.py --config configs/train.ini
```

Saves the best model state, training history CSV, and class list under
`train.model_dir`.

### 3. Estimate thresholds (validation set)

```bash
python scripts/estimate_thresholds.py \
    --config configs/train.ini \
    --model models/quick_study/best_state.pth \
    --out models/quick_study/thresholds.npy
```

### 4. Evaluate (test set)

```bash
python scripts/evaluate.py \
    --config configs/train.ini \
    --model models/quick_study/best_state.pth \
    --thresholds models/quick_study/thresholds.npy \
    --out-json models/quick_study/results.json
```

## Requirements

- Python 3.10+
- torch, torchvision
- opencv-python, scikit-learn, numpy, pandas, tqdm

```bash
pip install torch torchvision opencv-python scikit-learn numpy pandas tqdm
```

## Notes

- Runs on CPU (verified) or CUDA if available.
- The quick-study config caps each class at 100 images and trains for at
  most 20 epochs so a full cycle completes quickly; raise `max_per_class`
  and `max_epochs` for a full reproduction run.