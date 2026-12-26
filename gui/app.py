"""Main window for the phytoplankton CNN pipeline GUI.

Launch with ``python -m gui`` from the repository root.
"""

from __future__ import annotations

import json
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_DOWNLOAD_URL = "https://doi.org/10.25349/D95W2X"
DATASET_DOWNLOAD_TEXT = (
    "No local dataset directory is set. Download the Phytoplankton Image "
    "Dataset (Kraft et al. 2022, PANGAEA) from:\n"
    f"    {DATASET_DOWNLOAD_URL}\n"
    "After downloading, unzip it and point the 'Dataset directory' field "
    "above at the folder that contains one sub-folder per class of PNG images."
)


class _SignalWriter:
    """File-like object that forwards every write to a Qt signal."""

    def __init__(self, emit):
        self._emit = emit
        self._buffer = ""

    def write(self, text):
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._emit(line)

    def flush(self):
        if self._buffer.strip():
            self._emit(self._buffer)
            self._buffer = ""


class Worker(QThread):
    """Runs a long pipeline step off the UI thread and streams its output."""

    log = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        writer = _SignalWriter(self.log.emit)
        try:
            with redirect_stdout(writer):
                result = self._fn(self.log.emit)
            writer.flush()
            self.finished_ok.emit(result)
        except Exception:
            writer.flush()
            self.failed.emit(traceback.format_exc())


class LogPane(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.TypeWriter)
        self.setFont(mono)

    def append_line(self, line: str):
        self.appendPlainText(line)


class PipelineTab(QWidget):
    """Common scaffolding: explanation text, parameter form, run button, log."""

    def __init__(self, title: str, explanation: str, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)

        info = QLabel(explanation)
        info.setWordWrap(True)
        info.setFrameShape(QFrame_StyledPanel)
        info.setFrameShadow(QFrame_Sunken)
        info.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(info)

        self.form = QFormLayout()
        layout.addLayout(self.form)

        buttons = QHBoxLayout()
        self.run_button = QPushButton(f"Run {title}")
        buttons.addWidget(self.run_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.log_pane = LogPane()
        layout.addWidget(QLabel("Log:"))
        layout.addWidget(self.log_pane, stretch=1)

        self._worker = None

    def add_row(self, label: str, widget: QWidget):
        self.form.addRow(label, widget)

    def log(self, line: str):
        self.log_pane.append_line(line)

    def start(self, fn):
        if self._worker is not None and self._worker.isRunning():
            self.log("A task is already running in this tab; please wait.")
            return
        self.run_button.setEnabled(False)
        self._worker = Worker(fn, self)
        self._worker.log.connect(self.log)
        self._worker.finished_ok.connect(self._on_ok)
        self._worker.failed.connect(self._on_fail)
        self._worker.start()

    def _on_ok(self, result):
        self.run_button.setEnabled(True)
        self.on_result(result)

    def _on_fail(self, tb: str):
        self.run_button.setEnabled(True)
        self.log("ERROR during run:")
        self.log(tb)

    def on_result(self, result):
        pass


# Small helpers so the styled frame constants above resolve without extra imports.
from PySide6.QtWidgets import QFrame  # noqa: E402

QFrame_StyledPanel = QFrame.StyledPanel
QFrame_Sunken = QFrame.Sunken


class SamplingTab(PipelineTab):
    def __init__(self, app, parent=None):
        super().__init__(
            "Sampling",
            "Sampling performs a stratified 60/20/20 split of every class folder "
            "into train / validation / test image lists and writes a manifest CSV "
            "(columns: path, class, label, split). Use 'Max images per class' to "
            "cap how many images of each class are kept — this is what makes a "
            "quick study feasible on CPU. The same split (fixed random seed) is "
            "reproduced by the training, threshold and evaluation steps, so all "
            "steps see exactly the same data.",
            parent,
        )
        self.app = app

        self.max_per_class = QLineEdit("20")
        self.add_row("Max images per class:", self.max_per_class)

        self.split = QLineEdit("0.6,0.2,0.2")
        self.add_row("Train/val/test split:", self.split)

        self.seed = QLineEdit("42")
        self.add_row("Random seed:", self.seed)

        self.out_path = QLineEdit(str(ROOT / "manifests" / "quick.csv"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_out)
        row = QHBoxLayout()
        row.addWidget(self.out_path)
        row.addWidget(browse)
        w = QWidget()
        w.setLayout(row)
        self.add_row("Manifest CSV:", w)

        self.run_button.clicked.connect(self._run)

    def _pick_out(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Choose manifest CSV", self.out_path.text(), "CSV files (*.csv)"
        )
        if path:
            self.out_path.setText(path)

    def _run(self):
        dataset = self.app.dataset_dir()
        if not dataset:
            self.log("Set the dataset directory first (see the top of the window).")
            return

        def task(emit):
            from phylo_cnn.data import stratified_split
            import csv

            split = tuple(float(x) for x in self.split.text().split(","))
            max_per_class = int(self.max_per_class.text())
            seed = int(self.seed.text())
            out = Path(self.out_path.text())

            emit(f"Sampling dataset at {dataset} …")
            train_x, val_x, test_x, le = stratified_split(
                dataset, split=split, max_per_class=max_per_class,
                random_seed=seed,
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for split_name, paths in (("train", train_x), ("val", val_x), ("test", test_x)):
                for p in paths:
                    cls = Path(p).parent.name
                    rows.append({"path": str(p), "class": cls,
                                 "label": le.transform([cls])[0], "split": split_name})
            with open(out, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=["path", "class", "label", "split"])
                writer.writeheader()
                writer.writerows(rows)
            emit(f"Wrote {len(rows)} rows to {out}")
            emit(f"  train: {len(train_x)}  val: {len(val_x)}  test: {len(test_x)}")
            emit(f"  classes: {len(le.classes_)}")
            return {"rows": len(rows), "out": str(out)}

        self.start(task)


class TrainingTab(PipelineTab):
    def __init__(self, app, parent=None):
        super().__init__(
            "Training",
            "Training fine-tunes a pre-trained ResNet-18 (ImageNet weights) on the "
            "sampled images. The original classification head is replaced by a new "
            "256→128→num_classes head and a 3-step learning-rate schedule is used: "
            "epochs 1-5 train only the new head (lr 0.01); epochs 6-15 unfreeze the "
            "last conv block; from epoch 16 the whole backbone is fine-tuned. "
            "Training images are randomly oversampled so every class has at least "
            "'Oversample until' images, and augmentations (flips, translation, "
            "zoom, rotation, brightness) are applied on the fly. The best model "
            "(by validation loss) is saved as best_state.pth together with "
            "history.csv and classes.json in the model directory. Training stops "
            "early if validation loss does not improve for 12 epochs.",
            parent,
        )
        self.app = app

        self.epochs = QLineEdit("6")
        self.add_row("Max epochs:", self.epochs)

        self.batch_size = QLineEdit("32")
        self.add_row("Batch size:", self.batch_size)

        self.oversample_until = QLineEdit("100")
        self.add_row("Oversample until (min images/class):", self.oversample_until)

        self.model_dir = QLineEdit(str(ROOT / "models" / "quick_study"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_dir)
        row = QHBoxLayout()
        row.addWidget(self.model_dir)
        row.addWidget(browse)
        w = QWidget()
        w.setLayout(row)
        self.add_row("Model directory:", w)

        self.run_button.clicked.connect(self._run)

    def _pick_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Choose model directory", self.model_dir.text())
        if path:
            self.model_dir.setText(path)

    def _run(self):
        dataset = self.app.dataset_dir()
        if not dataset:
            self.log("Set the dataset directory first (see the top of the window).")
            return

        def task(emit):
            import torch
            from phylo_cnn.data import stratified_split, oversample, make_loaders
            from phylo_cnn.image import get_transforms
            from phylo_cnn.network import PhyloNet, build_optimizer, LRSchedule
            from phylo_cnn.train import train

            torch.manual_seed(42)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            emit(f"Device: {device}")

            split = (0.6, 0.2, 0.2)
            max_per_class = 20
            train_x, val_x, test_x, le = stratified_split(
                dataset, split=split, max_per_class=max_per_class, random_seed=42
            )
            train_y = le.transform([Path(p).parent.name for p in train_x])
            val_y = le.transform([Path(p).parent.name for p in val_x])

            until = int(self.oversample_until.text())
            if until > 0:
                train_x, train_y = oversample(train_x, train_y, until=until)
            emit(f"Training images after oversampling: {len(train_x)}")

            train_tf, eval_tf = get_transforms(
                augmentations=["flip_horizontal", "flip_vertical", "translate",
                               "zoom", "rotate", "brightness"],
                img_shape=(180, 180), border="mode",
            )
            bs = int(self.batch_size.text())
            train_loader, val_loader, _ = make_loaders(
                train_x, train_y, val_x, val_y,
                train_transform=train_tf, eval_transform=eval_tf,
                batch_size=bs, num_workers=0,
            )

            net = PhyloNet("resnet18", num_classes=len(le.classes_), head=(256, 128),
                           weights="DEFAULT").to(device)
            optimizer = build_optimizer(net, lr=0.01)
            schedule = LRSchedule(net, optimizer, step_1=5, step_2=15)

            model_dir = Path(self.model_dir.text())
            model_dir.mkdir(parents=True, exist_ok=True)
            best = train(net, train_loader, val_loader, optimizer, device,
                         model_dir, max_epochs=int(self.epochs.text()),
                         early_stop_patience=12, lr_schedule=schedule)
            with open(model_dir / "classes.json", "w") as fh:
                json.dump(list(le.classes_), fh, indent=2)
            emit(f"Best model saved to {best}")
            return {"model": str(model_dir / "best_state.pth")}

        self.start(task)


class ThresholdTab(PipelineTab):
    def __init__(self, app, parent=None):
        super().__init__(
            "Threshold estimation",
            "This step computes one confidence threshold per class on the "
            "validation set. The trained model predicts class probabilities for "
            "every validation image; for each class, candidate thresholds are "
            "scored by one-vs-rest F1 and the threshold with the best F1 is "
            "kept. At evaluation time, images whose top class probability is "
            "below its class threshold are rejected (not identified) — this is "
            "the paper's rejection-filtering mechanism. The result is saved as "
            "thresholds.npy in the model directory.",
            parent,
        )
        self.app = app

        self.model_dir = QLineEdit(str(ROOT / "models" / "quick_study"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_dir)
        row = QHBoxLayout()
        row.addWidget(self.model_dir)
        row.addWidget(browse)
        w = QWidget()
        w.setLayout(row)
        self.add_row("Model directory:", w)

        self.num_candidates = QLineEdit("100")
        self.add_row("Threshold candidates per class:", self.num_candidates)

        self.run_button.clicked.connect(self._run)

    def _pick_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Choose model directory", self.model_dir.text())
        if path:
            self.model_dir.setText(path)

    def _run(self):
        dataset = self.app.dataset_dir()
        if not dataset:
            self.log("Set the dataset directory first (see the top of the window).")
            return

        def task(emit):
            import numpy as np
            import torch
            from phylo_cnn.data import stratified_split, make_loaders
            from phylo_cnn.image import get_transforms
            from phylo_cnn.network import PhyloNet
            from phylo_cnn.evaluate import predict_probs, find_thresholds

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_dir = Path(self.model_dir.text())
            model_path = model_dir / "best_state.pth"
            if not model_path.exists():
                raise FileNotFoundError(f"No trained model at {model_path}. Run Training first.")

            train_x, val_x, test_x, le = stratified_split(
                dataset, split=(0.6, 0.2, 0.2), max_per_class=20, random_seed=42
            )
            val_y = le.transform([Path(p).parent.name for p in val_x])
            _, eval_tf = get_transforms(augmentations=[], img_shape=(180, 180), border="mode")
            _, val_loader, _ = make_loaders(
                [], [], val_x, val_y, eval_transform=eval_tf, batch_size=32, num_workers=0
            )

            net = PhyloNet("resnet18", num_classes=len(le.classes_), head=(256, 128),
                           weights=None).to(device)
            net.load_state_dict(torch.load(model_path, map_location=device))
            emit(f"Predicting probabilities for {len(val_x)} validation images …")
            probs, labels = predict_probs(net, val_loader, device)
            thresholds = find_thresholds(probs, labels, len(le.classes_),
                                         num_candidates=int(self.num_candidates.text()))
            out = model_dir / "thresholds.npy"
            np.save(out, thresholds)
            for name, t in zip(le.classes_, thresholds):
                emit(f"  {name}: {t:.4f}")
            emit(f"Saved {len(thresholds)} thresholds to {out}")
            return {"out": str(out)}

        self.start(task)


class EvaluationTab(PipelineTab):
    def __init__(self, app, parent=None):
        super().__init__(
            "Evaluation",
            "Evaluation runs the trained model on the held-out test split. "
            "Logits are converted to probabilities with the paper's smoothing "
            "softmax(logits × ln(1.3)). Each prediction is kept only if its top "
            "probability exceeds the class threshold from the Threshold "
            "estimation step; everything else is rejected. The tab then reports "
            "per-class precision / recall / F1, the weighted-average F1 (the "
            "paper's headline metric), accuracy on kept images and the overall "
            "rejection rate. Results are also written to results.json in the "
            "model directory.",
            parent,
        )
        self.app = app

        self.model_dir = QLineEdit(str(ROOT / "models" / "quick_study"))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_dir)
        row = QHBoxLayout()
        row.addWidget(self.model_dir)
        row.addWidget(browse)
        w = QWidget()
        w.setLayout(row)
        self.add_row("Model directory:", w)

        self.run_button.clicked.connect(self._run)

        self.summary = QLabel("Run an evaluation to see results here.")
        self.summary.setWordWrap(True)
        self.form.addRow("Summary:", self.summary)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Class", "Precision", "Recall", "F1", "Support"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        layout = self.layout()
        layout.addWidget(QLabel("Per-class results:"))
        layout.addWidget(self.table, stretch=1)

    def _pick_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Choose model directory", self.model_dir.text())
        if path:
            self.model_dir.setText(path)

    def _run(self):
        dataset = self.app.dataset_dir()
        if not dataset:
            self.log("Set the dataset directory first (see the top of the window).")
            return

        def task(emit):
            import numpy as np
            import torch
            from phylo_cnn.data import stratified_split, make_loaders
            from phylo_cnn.image import get_transforms
            from phylo_cnn.network import PhyloNet
            from phylo_cnn.evaluate import predict_probs, evaluate_with_thresholds

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model_dir = Path(self.model_dir.text())
            model_path = model_dir / "best_state.pth"
            thr_path = model_dir / "thresholds.npy"
            if not model_path.exists():
                raise FileNotFoundError(f"No trained model at {model_path}. Run Training first.")
            if not thr_path.exists():
                raise FileNotFoundError(f"No thresholds at {thr_path}. Run Threshold estimation first.")

            _, _, test_x, le = stratified_split(
                dataset, split=(0.6, 0.2, 0.2), max_per_class=20, random_seed=42
            )
            test_y = le.transform([Path(p).parent.name for p in test_x])
            _, eval_tf = get_transforms(augmentations=[], img_shape=(180, 180), border="mode")
            _, _, test_loader = make_loaders(
                [], [], [], [], test_x=test_x, test_y=test_y,
                eval_transform=eval_tf, batch_size=32, num_workers=0,
            )

            net = PhyloNet("resnet18", num_classes=len(le.classes_), head=(256, 128),
                           weights=None).to(device)
            net.load_state_dict(torch.load(model_path, map_location=device))
            emit(f"Predicting probabilities for {len(test_x)} test images …")
            probs, labels = predict_probs(net, test_loader, device)
            thresholds = np.load(thr_path)
            results = evaluate_with_thresholds(probs, labels, thresholds, le.classes_)

            emit(f"Weighted-average F1: {results['weighted_f1']:.4f}")
            emit(f"Accuracy on kept images: {results['accuracy_kept']:.4f}")
            emit(f"Rejection rate: {results['rejection_rate']:.4f} "
                 f"({results['total'] - results['kept']}/{results['total']} rejected)")

            out_json = model_dir / "results.json"
            payload = {k: v for k, v in results.items() if k != "confusion_matrix"}
            payload["confusion_matrix"] = results["confusion_matrix"].tolist()
            with open(out_json, "w") as fh:
                json.dump(payload, fh, indent=2)
            emit(f"Wrote {out_json}")
            return results

        self.start(task)

    def on_result(self, results):
        self.summary.setText(
            f"Weighted-average F1: {results['weighted_f1']:.4f}   |   "
            f"Accuracy on kept: {results['accuracy_kept']:.4f}   |   "
            f"Rejection rate: {results['rejection_rate']:.4f}"
        )
        per_class = results["per_class"]  # dict keyed by class name -> precision/recall/f1/support
        self.table.setRowCount(len(per_class))
        for row, (cls, m) in enumerate(sorted(per_class.items())):
            self.table.setItem(row, 0, QTableWidgetItem(str(cls)))
            for col, key in ((1, "precision"), (2, "recall"), (3, "f1")):
                val = m.get(key)
                self.table.setItem(row, col, QTableWidgetItem("" if val is None else f"{val:.3f}"))
            self.table.setItem(row, 4, QTableWidgetItem(str(m.get("support", ""))))


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phytoplankton CNN Pipeline (Kraft et al. 2022)")
        self.resize(1000, 780)

        layout = QVBoxLayout(self)

        # --- Dataset location -------------------------------------------------
        box = QGroupBox("Dataset")
        form = QFormLayout(box)
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setPlaceholderText(
            "Folder containing one sub-folder per class of PNG images"
        )
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._pick_dataset)
        row = QHBoxLayout()
        row.addWidget(self.dataset_edit)
        row.addWidget(browse)
        w = QWidget()
        w.setLayout(row)
        form.addRow("Dataset directory:", w)

        self.download_label = QLabel(DATASET_DOWNLOAD_TEXT)
        self.download_label.setWordWrap(True)
        self.download_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.download_label.setOpenExternalLinks(True)
        link = QLabel(
            f'<a href="{DATASET_DOWNLOAD_URL}">{DATASET_DOWNLOAD_URL}</a>'
        )
        link.setTextInteractionFlags(Qt.TextBrowserInteraction)
        link.setOpenExternalLinks(True)
        dl_row = QHBoxLayout()
        dl_row.addWidget(self.download_label, stretch=1)
        dl_row.addWidget(link)
        form.addRow(dl_row)
        layout.addWidget(box)

        # --- Tabs -------------------------------------------------------------
        self.tabs = QTabWidget()
        self.sampling_tab = SamplingTab(self)
        self.training_tab = TrainingTab(self)
        self.threshold_tab = ThresholdTab(self)
        self.eval_tab = EvaluationTab(self)
        self.tabs.addTab(self.sampling_tab, "1. Sampling")
        self.tabs.addTab(self.training_tab, "2. Training")
        self.tabs.addTab(self.threshold_tab, "3. Thresholds")
        self.tabs.addTab(self.eval_tab, "4. Evaluation")
        layout.addWidget(self.tabs, stretch=1)

        self.dataset_edit.textChanged.connect(self._update_download_visibility)
        self._update_download_visibility(self.dataset_edit.text())

    def _pick_dataset(self):
        path = QFileDialog.getExistingDirectory(
            self, "Choose labeled dataset directory", self.dataset_edit.text() or str(ROOT)
        )
        if path:
            self.dataset_edit.setText(path)

    def dataset_dir(self):
        path = self.dataset_edit.text().strip()
        if not path:
            return ""
        p = Path(path)
        if not p.is_dir():
            return ""
        return str(p)

    def _update_download_visibility(self, text: str):
        has_dir = bool(self.dataset_dir())
        self.download_label.setVisible(not has_dir)


def main():
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()