"""Optional same-layer RGB/IR interaction at the P3 fusion point."""

import torch
from torch import nn
from torch.nn import functional as F

from .cross_resolution import DirectConcatFusion


class P3MultiplyFusion(DirectConcatFusion):
    """Add an 8-channel product of projected RGB tiles and native IR cells."""

    uses_native_ir = True
    interaction_channels = 8

    def __init__(self, channels, mean_center=False):
        super().__init__(channels)
        self.mean_center = mean_center

        # Keep shared weights and the initialization of later layers identical to D.
        baseline_projection = self.project[0]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed() ^ 1)
            self.rgb_project = nn.Conv2d(channels, self.interaction_channels, 1, bias=False)
            self.ir_project = nn.Conv2d(channels, self.interaction_channels, 1, bias=False)
            projection = nn.Conv2d(channels * 2 + self.interaction_channels, channels, 1, bias=False)
        with torch.no_grad():
            projection.weight[:, :channels * 2].copy_(baseline_projection.weight)
        self.project[0] = projection

    def _interaction(self, rgb, ir):
        rgb = self.rgb_project(rgb)
        ir = self.ir_project(ir)
        batch, channels, height, width = ir.shape
        tiles = rgb.reshape(batch, channels, height, 2, width, 2)
        if self.mean_center:
            tiles = tiles - tiles.mean(dim=(3, 5), keepdim=True)
        return (tiles * ir[:, :, :, None, :, None]).reshape_as(rgb)

    def forward(self, rgb, ir):
        height, width = ir.shape[-2:]
        if rgb.shape[-2:] != (height * 2, width * 2):
            raise ValueError("P3 2x2 multiplication requires RGB height and width to be twice native IR")
        interaction = self._interaction(rgb, ir)
        ir_aligned = F.interpolate(ir, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        return self.project(torch.cat((rgb, ir_aligned, interaction), dim=1))
