"""Dimension-aware selective integration from HCF-Net."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Bag(nn.Module):
    def forward(self, coarse, fine, gate):
        weight = torch.sigmoid(gate)
        return weight * coarse + (1 - weight) * fine


class DASI(nn.Module):
    """Fuse coarser and finer features using a gate at the target resolution."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.bag = Bag()
        self.tail_conv = nn.Conv2d(out_features, out_features, 1)
        self.conv = nn.Conv2d(out_features // 2, out_features // 4, 1)
        self.bns = nn.BatchNorm2d(out_features)
        self.skips = nn.Conv2d(in_features[1], out_features, 1)
        self.skips_2 = nn.Conv2d(in_features[0], out_features, 1)
        self.skips_3 = nn.Conv2d(in_features[2], out_features, 3, stride=2, dilation=2, padding=2)
        self.silu = nn.SiLU()

    def forward(self, features):
        coarse, target, fine = features
        if fine is not None:
            fine = self.skips_3(fine).chunk(4, dim=1)
        if coarse is not None:
            coarse = F.interpolate(self.skips_2(coarse), size=target.shape[-2:], mode="bilinear", align_corners=True)
            coarse = coarse.chunk(4, dim=1)

        skip = self.skips(target)
        gates = skip.chunk(4, dim=1)
        if fine is None:
            groups = [self.conv(torch.cat((gate, part), dim=1)) for gate, part in zip(gates, coarse)]
        elif coarse is None:
            groups = [self.conv(torch.cat((gates[0], part), dim=1)) for part in fine]
        else:
            groups = [self.bag(low, high, gate) for low, high, gate in zip(coarse, fine, gates)]

        fused = self.tail_conv(torch.cat(groups, dim=1))
        return self.silu(self.bns(fused + skip))
