"""Cross-layer concatenation of RGB P3 and infrared P2 in 2:1 mode."""

import torch
from torch import nn

from .cross_resolution import DirectConcatFusion


class CrossLayerConcatFusion(DirectConcatFusion):
    """Match the infrared channel count and reuse the direct concatenation block."""

    ir_stage = "p2"

    def __init__(self, rgb_channels, ir_channels):
        super().__init__(rgb_channels)
        # Keep the common layers' initialization identical to direct concatenation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 1)
            self.ir_project = nn.Conv2d(ir_channels, rgb_channels, 1, bias=False)

    def forward(self, rgb, ir):
        return super().forward(rgb, self.ir_project(ir))
