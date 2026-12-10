"""Package LSCSBD detection head with independent BN for each feature level."""

import torch
from torch import nn

from .block import DFL
from .conv import Conv
from .lscd import Detect_LSCD, Scale


class Detect_LSCSBD(Detect_LSCD):
    """Share convolution weights while keeping normalization specific to each scale."""

    def __init__(self, nc=80, hidc=256, ch=()):
        nn.Module.__init__(self)
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)
        self.conv = nn.ModuleList(nn.Sequential(Conv(c, hidc, 3)) for c in ch)
        self.share_conv = nn.Sequential(nn.Conv2d(hidc, hidc, 3, padding=1), nn.Conv2d(hidc, hidc, 1))
        self.separate_bn = nn.ModuleList(nn.Sequential(nn.BatchNorm2d(hidc), nn.BatchNorm2d(hidc)) for _ in ch)
        self.act = nn.SiLU()
        self.cv2 = nn.Conv2d(hidc, 4 * self.reg_max, 1)
        self.cv3 = nn.Conv2d(hidc, nc, 1)
        self.scale = nn.ModuleList(Scale() for _ in ch)
        self.dfl = DFL(self.reg_max)

    def forward(self, x):
        for i in range(self.nl):
            features = self.conv[i](x[i])
            for conv, bn in zip(self.share_conv, self.separate_bn[i]):
                features = self.act(bn(conv(features)))
            x[i] = torch.cat((self.scale[i](self.cv2(features)), self.cv3(features)), dim=1)
        if self.training:
            return x
        predictions = self._inference(x)
        return predictions if self.export else (predictions, x)
