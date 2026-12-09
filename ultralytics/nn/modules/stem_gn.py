"""YOLO stem convolution with per-image group normalization."""

from torch import nn

from .conv import Conv, autopad


class ConvGN(nn.Module):
    """Apply an ordinary convolution, group normalization, and SiLU."""

    def __init__(self, c1, c2, k=1, s=1, num_groups=4):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k), bias=False)
        # Match the epsilon used by the baseline's initialized BatchNorm layers.
        self.norm = nn.GroupNorm(num_groups, c2, eps=1e-3)
        self.act = Conv.default_act

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))
