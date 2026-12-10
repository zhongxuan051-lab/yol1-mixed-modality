"""Space-to-depth downsampling from SPD-Conv."""

import torch
from torch import nn

from .conv import Conv


class SPDConv(nn.Module):
    """Move the four spatial offsets into channels before a stride-one convolution."""

    def __init__(self, c1, c2):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k=3)

    def forward(self, x):
        offsets = (
            x[..., ::2, ::2],
            x[..., 1::2, ::2],
            x[..., ::2, 1::2],
            x[..., 1::2, 1::2],
        )
        return self.conv(torch.cat(offsets, dim=1))
