"""Context Anchor Attention and the pointwise fusion operators from the local pack."""

import torch
from torch import nn

from .conv import Conv


class CAA_HSFPN(nn.Module):
    """Return gated features on lateral paths and gate weights on top-down paths."""

    def __init__(self, ch, flag=True, h_kernel_size=11, v_kernel_size=11):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = Conv(ch, ch)
        self.h_conv = nn.Conv2d(ch, ch, (1, h_kernel_size), padding=(0, h_kernel_size // 2), groups=ch)
        self.v_conv = nn.Conv2d(ch, ch, (v_kernel_size, 1), padding=(v_kernel_size // 2, 0), groups=ch)
        self.conv2 = Conv(ch, ch)
        self.act = nn.Sigmoid()
        self.flag = flag

    def forward(self, x):
        out = self.act(self.conv2(self.v_conv(self.h_conv(self.conv1(self.avg_pool(x))))))
        return out * x if self.flag else out


class Multiply(nn.Module):
    """Apply a context gate to the other feature map."""

    def forward(self, x):
        return x[0] * x[1]


class Add(nn.Module):
    """Sum the aligned fusion inputs."""

    def forward(self, x):
        return torch.sum(torch.stack(x, dim=0), dim=0)
