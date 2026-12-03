"""Cross-layer concatenation of RGB P3 and infrared P2 in 2:1 mode."""

import torch
from torch import nn
from torch.nn import functional as F

from .cross_resolution import DirectConcatFusion


class CrossLayerConcatFusion(DirectConcatFusion):
    """Match the infrared channel count and reuse the direct concatenation block."""

    ir_stage = "p2"

    def __init__(self, rgb_channels, ir_channels, blur_ir=False):
        super().__init__(rgb_channels)
        self.blur_ir = blur_ir
        # Keep the common layers' initialization identical to direct concatenation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 1)
            self.ir_project = nn.Conv2d(ir_channels, rgb_channels, 1, bias=False)

    def forward(self, rgb, ir):
        if getattr(self, "blur_ir", False):
            ir = F.avg_pool2d(F.pad(ir, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        return super().forward(rgb, self.ir_project(ir))
