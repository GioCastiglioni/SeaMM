"""Pretraining projection head."""

from collections import OrderedDict

import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm


class SyncBatchNormCPU(nn.SyncBatchNorm):
    """SyncBatchNorm that runs as plain BatchNorm on CPU tensors (torch's raises there under DDP).

    On GPU it syncs statistics across ranks when a process group exists, and is plain BN otherwise.
    """

    def forward(self, x):
        if x.device.type == "cpu":
            return _BatchNorm.forward(self, x)
        return super().forward(x)


class Projector(nn.Module):
    """Linear(in, hidden) -> BN -> ReLU -> Linear(hidden, hidden) -> BN -> ReLU -> Linear(hidden, out).

    Applied to each (view, mask) batch separately, so BN statistics are per call.
    `sync_bn=True` uses SyncBN, False uses BatchNorm1d.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 512, out_dim: int = 256, sync_bn: bool = True):
        super().__init__()
        bn = SyncBatchNormCPU if sync_bn else nn.BatchNorm1d
        self.in_dim, self.out_dim = in_dim, out_dim
        self.net = nn.Sequential(OrderedDict([
            ("layer1", nn.Linear(in_dim, hidden_dim)),
            ("bn1", bn(hidden_dim)),
            ("relu1", nn.ReLU(inplace=True)),
            ("layer2", nn.Linear(hidden_dim, hidden_dim)),
            ("bn2", bn(hidden_dim)),
            ("relu2", nn.ReLU(inplace=True)),
            ("layer3", nn.Linear(hidden_dim, out_dim)),
        ]))

    def forward(self, z):
        return self.net(z)
