"""Shared convolutional detection head from the local LSCD model configuration."""

import math

import torch
from torch import nn

from .block import DFL
from .conv import Conv, autopad
from .head import Detect


class Conv_GN(nn.Module):
    """Convolution followed by the package's 16-group normalization and SiLU."""

    def __init__(self, c1, c2, k=1, g=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, padding=autopad(k), groups=g, bias=False)
        self.gn = nn.GroupNorm(16, c2)
        self.act = Conv.default_act

    def forward(self, x):
        return self.act(self.gn(self.conv(x)))


class Scale(nn.Module):
    """Learn a scalar rescaling of one level's regression logits."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


class Detect_LSCD(Detect):
    """Project each scale independently, then apply a shared detection head."""

    def __init__(self, nc=80, hidc=256, ch=()):
        # Initialize the package's shared branches directly and reuse Detect's decoder.
        nn.Module.__init__(self)
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        self.conv = nn.ModuleList(nn.Sequential(Conv_GN(c, hidc, 3)) for c in ch)
        self.share_conv = nn.Sequential(Conv_GN(hidc, hidc, 3, g=hidc), Conv_GN(hidc, hidc, 1))
        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, self.nc, 1)
        self.scale = nn.ModuleList(Scale() for _ in ch)
        self.dfl = DFL(self.reg_max)

    def forward(self, x):
        for i in range(self.nl):
            features = self.share_conv(self.conv[i](x[i]))
            x[i] = torch.cat((self.scale[i](self.cv2(features)), self.cv3(features)), dim=1)
        if self.training:
            return x
        predictions = self._inference(x)
        return predictions if self.export else (predictions, x)

    def bias_init(self):
        """Use the package's shared classification prior at stride 16."""
        with torch.no_grad():
            self.cv2.bias.fill_(1.0)
            self.cv3.bias.fill_(math.log(5 / self.nc / (640 / 16) ** 2))
