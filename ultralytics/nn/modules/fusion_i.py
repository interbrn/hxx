"""Opt-in Protocol A experiment I: gate the IR input to B's P3 concatenation."""

import torch
from torch import nn

from .cross_layer_concat import CrossLayerConcatFusion
from .cross_resolution import DirectConcatFusion


class P3IRSpatialGateFusion(CrossLayerConcatFusion):
    """Learn one IR weight per spatial location from both modalities."""

    uses_native_ir = True

    def __init__(self, rgb_channels, ir_channels):
        super().__init__(rgb_channels, ir_channels)
        # Preserve B's RNG sequence for all other layers.
        with torch.random.fork_rng(devices=[]):
            self.spatial_gate = nn.Conv2d(2 * rgb_channels, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.zeros_(self.spatial_gate.bias)

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("P3 spatial gating requires RGB P3 and native IR P2 on equal grids")
        ir = self.ir_project(ir)
        weight = 2.0 * self.spatial_gate(torch.cat((rgb, ir), dim=1)).sigmoid()
        return DirectConcatFusion.forward(self, rgb, ir * weight)
