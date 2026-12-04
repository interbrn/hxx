"""Opt-in Protocol A P3 fusion experiments G and H."""

import torch
from torch import nn
from torch.nn import functional as F

from .cross_layer_concat import CrossLayerConcatFusion
from .cross_resolution import DirectConcatFusion
from .p3_multiply import P3MultiplyFusion


class P3HalfCenteredMultiplyFusion(P3MultiplyFusion):
    """Preserve half the RGB tile mean in the same 8-channel product as E/F."""

    def _interaction(self, rgb, ir):
        rgb = self.rgb_project(rgb)
        ir = self.ir_project(ir)
        batch, channels, height, width = ir.shape
        tiles = rgb.reshape(batch, channels, height, 2, width, 2)
        tiles = tiles - 0.5 * tiles.mean(dim=(3, 5), keepdim=True)
        return (tiles * ir[:, :, :, None, :, None]).reshape_as(rgb)


class P3IRAlignmentFusion(CrossLayerConcatFusion):
    """Sample projected IR P2 on the RGB P3 grid before B's channel concatenation."""

    uses_native_ir = True

    def __init__(self, rgb_channels, ir_channels):
        super().__init__(rgb_channels, ir_channels)
        # Preserve B's RNG sequence for all other layers.
        with torch.random.fork_rng(devices=[]):
            self.offset = nn.Conv2d(2 * rgb_channels, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def _sample_ir(self, ir, offsets):
        height, width = ir.shape[-2:]
        sample = ir.float() if ir.dtype in (torch.float16, torch.bfloat16) else ir
        # Build cell centers directly: affine_grid's internal bmm can downcast under AMP.
        y = (2 * torch.arange(height, device=sample.device, dtype=sample.dtype) + 1) / height - 1
        x = (2 * torch.arange(width, device=sample.device, dtype=sample.dtype) + 1) / width - 1
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=-1)
        # Offsets are (x, y) in feature cells, bounded to one cell in each direction.
        scale = grid.new_tensor((2.0 / width, 2.0 / height))
        delta = offsets.to(grid.dtype).tanh().permute(0, 2, 3, 1) * scale
        return F.grid_sample(
            sample, grid + delta, mode="bilinear", padding_mode="border", align_corners=False
        ).to(ir.dtype)

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("P3 IR alignment requires RGB P3 and native IR P2 on equal grids")
        ir = self.ir_project(ir)
        offsets = self.offset(torch.cat((rgb, ir), dim=1))
        return DirectConcatFusion.forward(self, rgb, self._sample_ir(ir, offsets))
