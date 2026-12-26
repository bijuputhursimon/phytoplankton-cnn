"""Model definition following Kraft et al. (2022).

The network is a pre-trained ResNet-18 (TorchVision, ImageNet weights) whose
final fully connected layer is replaced by a new head of three linear layers
(256 -> 128 -> num_classes in the paper's configuration). The new layers are
initialized with a uniform distribution U(-sqrt(k), sqrt(k)) where
k = 1 / in_features, as described in the paper. All remaining layers are
fine-tuned with a staged learning-rate schedule (see train.py).
"""

import math

import torch
from torch import nn, optim
from torchvision import models


def _init_uniform(module):
    """Initialize weights with U(-sqrt(k), sqrt(k)), k = 1/in_features."""
    if isinstance(module, nn.Linear):
        k = 1.0 / module.in_features
        bound = math.sqrt(k)
        nn.init.uniform_(module.weight, -bound, bound)
        if module.bias is not None:
            nn.init.uniform_(module.bias, -bound, bound)


class PhyloNet(nn.Module):
    """Pre-trained ResNet base + custom linear head.

    Parameters
    ----------
    name : str
        TorchVision model name, e.g. "resnet18".
    num_classes : int
        Number of output classes.
    head : list of int
        Hidden layer sizes of the new head. The final classification layer
        (num_classes) is appended automatically.
    weights : str or None
        "DEFAULT" for best available pre-trained weights, None for random.
    """

    def __init__(self, name="resnet18", num_classes=50, head=(256, 128),
                 weights="DEFAULT"):
        super().__init__()
        if weights == "DEFAULT":
            weights_name = "DEFAULT"
        elif weights:
            weights_name = weights
        else:
            weights_name = None

        base = getattr(models, name)(weights=weights_name)
        in_features = base.fc.in_features
        base.fc = nn.Identity()
        self.base = base

        layers = []
        prev = in_features
        for size in head:
            layers.append(nn.Linear(prev, size))
            layers.append(nn.ReLU())
            prev = size
        layers.append(nn.Linear(prev, num_classes))
        self.head = nn.Sequential(*layers)
        self.head.apply(_init_uniform)

    def forward(self, x):
        features = self.base(x)
        return self.head(features)


def freeze(module):
    for p in module.parameters():
        p.requires_grad = False


def make_trainable(module):
    for p in module.parameters():
        p.requires_grad = True


def build_optimizer(net, lr):
    """Optimizer with three parameter groups matching the paper's schedule.

    Group 0: head layers (always trainable)
    Group 1: last conv block of the base (unfrozen at step 2)
    Group 2: remaining base layers (unfrozen at step 3)
    """
    freeze(net.base)
    head_params = [p for p in net.head.parameters() if p.requires_grad]
    last_conv = list(net.base.children())[-2]  # layer4 for ResNets
    last_conv_params = [p for p in last_conv.parameters()]
    base_params = [
        p for n, p in net.base.named_parameters()
        if not n.startswith("layer4.")
    ]
    return optim.Adam(
        [
            {"params": head_params, "lr": lr},
            {"params": last_conv_params, "lr": 0.0},
            {"params": base_params, "lr": 0.0},
        ]
    )


class LRSchedule:
    """Three-step learning-rate schedule from Kraft et al. (2022).

    Step 1 (epochs 1-5):    only the new head layers train, lr = 0.01
    Step 2 (epochs 6-15):   + last conv layer at lr = 0.001,
                            head layers at lr = 0.005
    Step 3 (epoch 16+):     all base layers at lr = 0.0001,
                            last base layer at lr = 0.001,
                            head layers at lr = 0.0025
    """

    def __init__(self, net, optimizer, step_1=5, step_2=15, verbose=True):
        self.net = net
        self.optimizer = optimizer
        self.step_1 = step_1
        self.step_2 = step_2
        self.verbose = verbose
        self.current_step = 0

    def __call__(self, epoch):
        if epoch <= self.step_1:
            target = 1
        elif epoch <= self.step_2:
            target = 2
        else:
            target = 3
        if target == self.current_step:
            return
        self.current_step = target
        if target == 1:
            lrs = [0.01, 0.0, 0.0]
        elif target == 2:
            make_trainable(list(self.net.base.children())[-2])
            lrs = [0.005, 0.001, 0.0]
        else:
            make_trainable(self.net.base)
            lrs = [0.0025, 0.001, 0.0001]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        if self.verbose:
            print(f"[INFO] LR schedule step {target} at epoch {epoch}: "
                  f"head={lrs[0]}, last_conv={lrs[1]}, base={lrs[2]}")