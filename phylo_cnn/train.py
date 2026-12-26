"""Training loop following Kraft et al. (2022).

* Categorical cross-entropy loss, Adam optimizer.
* Three-step LR schedule (see network.LRSchedule).
* Early stopping when validation loss does not decrease for
  `early_stop_patience` epochs (12 in the paper).
* Best model state saved by validation loss.
"""

import time
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm


def train_epoch(net, loader, optimizer, loss_fn, device):
    net.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = net(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(net, loader, loss_fn, device):
    net.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = net(x)
        loss = loss_fn(out, y)
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += len(y)
    return total_loss / total, correct / total


def train(net, train_loader, val_loader, optimizer, device, model_dir,
          max_epochs=100, early_stop_patience=12, lr_schedule=None,
          log_every=1):
    """Train the network with early stopping on validation loss.

    Returns the path to the best saved model state.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    loss_fn = nn.CrossEntropyLoss()
    best_state = model_dir / "best_state.pth"
    history_path = model_dir / "history.csv"
    history = []

    def write_history():
        with open(history_path, "w") as fh:
            fh.write("epoch,train_loss,train_acc,val_loss,val_acc\n")
            for h in history:
                fh.write(f"{h['epoch']},{h['train_loss']:.6f},"
                         f"{h['train_acc']:.6f},{h['val_loss']:.6f},"
                         f"{h['val_acc']:.6f}\n")
    min_val_loss = float("inf")
    no_improvement = 0

    for epoch in range(1, max_epochs + 1):
        if lr_schedule:
            lr_schedule(epoch)
        t0 = time.time()
        train_loss, train_acc = train_epoch(net, train_loader, optimizer,
                                            loss_fn, device)
        val_loss, val_acc = evaluate(net, val_loader, loss_fn, device)
        elapsed = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} "
              f"train_acc {train_acc:.3f} | val_loss {val_loss:.4f} "
              f"val_acc {val_acc:.3f} | {elapsed:.1f}s", flush=True)
        write_history()

        if val_loss < min_val_loss - 1e-5:
            min_val_loss = val_loss
            no_improvement = 0
            torch.save(net.state_dict(), best_state)
            print(f"  [INFO] New best val loss {val_loss:.4f}, saved state",
                  flush=True)
        else:
            no_improvement += 1
            if no_improvement >= early_stop_patience:
                print(f"  [INFO] Early stopping: no val loss improvement "
                      f"for {no_improvement} epochs")
                break

    write_history()
    return best_state