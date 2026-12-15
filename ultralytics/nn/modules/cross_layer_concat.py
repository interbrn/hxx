"""Concatenate each selected RGB stage with the preceding native IR stage."""

import torch
from torch import nn
from torch.nn import functional as F

from .cross_resolution import DirectConcatFusion


class CrossLayerConcatFusion(DirectConcatFusion):
    """Match the infrared channel count and reuse the direct concatenation block."""

    ir_stage = "p2"
    uses_native_ir = True

    def __init__(self, rgb_channels, ir_channels, blur_ir=False, ir_stage=None):
        super().__init__(rgb_channels)
        if ir_stage is not None:
            self.ir_stage = ir_stage
        self.blur_ir = blur_ir
        # Keep the common layers' initialization identical to direct concatenation.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 1)
            self.ir_project = nn.Conv2d(ir_channels, rgb_channels, 1, bias=False)

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("Cross-layer fusion requires spatially matched native features")
        if getattr(self, "blur_ir", False):
            ir = F.avg_pool2d(F.pad(ir, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        return super().forward(rgb, self.ir_project(ir))
