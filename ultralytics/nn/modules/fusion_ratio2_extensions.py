"""Opt-in 2:1 variants extending the B and H fusion paths."""

import torch
from torch import nn
from torch.nn import functional as F

from .cross_layer_concat import CrossLayerConcatFusion
from .fusion_gh import P3IRAlignmentFusion
from .cross_resolution import DirectConcatFusion


PRODUCT_IR_STAGES = {
    "cross_layer_p3_half_centered_mul": "p3",
    "cross_layer_p3_pointwise_mul": "p2",
}
EXTRA_CROSS_LAYER_FUSIONS = frozenset(PRODUCT_IR_STAGES) | {
    "cross_layer_ir_p2_peak_preserve",
    "cross_layer_ir_p2_avg_residual",
    "cross_layer_p3_ir_peak_residual",
    "cross_layer_ir_gated_alignment",
    "cross_layer_p23_concat",
}


class CrossLayerP3ProductFusion(CrossLayerConcatFusion):
    """Keep B's projection and add a low-dimensional product before its BN."""

    uses_native_ir = True
    interaction_channels = 8

    def __init__(self, rgb_channels, ir_channels, interaction_ir_channels, interaction_ir_stage):
        super().__init__(rgb_channels, ir_channels)
        if interaction_ir_stage not in ("p2", "p3"):
            raise ValueError("The P3 product requires an IR P2 or P3 interaction input")
        self.interaction_ir_stage = interaction_ir_stage
        width = self.interaction_channels
        with torch.random.fork_rng(devices=[]):
            self.product_rgb = nn.Conv2d(rgb_channels, width, 1, bias=False)
            self.product_ir = nn.Conv2d(interaction_ir_channels, width, 1, bias=False)
            self.product_out = nn.Conv2d(width, rgb_channels, 1, bias=False)
        nn.init.zeros_(self.product_out.weight)

    def _product(self, rgb, interaction_ir):
        # Bound both signed projections before the FP16 Hadamard product.
        rgb = self.product_rgb(rgb).tanh()
        ir = self.product_ir(interaction_ir).tanh()
        if self.interaction_ir_stage == "p2":
            if rgb.shape[-2:] != ir.shape[-2:]:
                raise ValueError("The pointwise P3 product requires equal RGB and IR grids")
            return rgb * ir

        batch, channels, height, width = ir.shape
        if rgb.shape[-2:] != (2 * height, 2 * width):
            raise ValueError("The half-centered P3 product requires one IR cell per RGB 2x2 tile")
        tiles = rgb.reshape(batch, channels, height, 2, width, 2)
        tiles = tiles - 0.5 * tiles.mean(dim=(3, 5), keepdim=True)
        return (tiles * ir[:, :, :, None, :, None]).reshape_as(rgb)

    def forward(self, rgb, ir, interaction_ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("The P3 concatenation requires RGB P3 and native IR P2 on equal grids")
        main = self.project[0](torch.cat((rgb, self.ir_project(ir)), dim=1))
        residual = self.product_out(self._product(rgb, interaction_ir))
        return self.project[2](self.project[1](main + residual))


class IRP2PeakResidual(nn.Module):
    """Preserve local feature peaks alongside the existing stride-2 IR convolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.project = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, ir_p1):
        # Match the centers of the existing 3x3, stride-2, padding-1 convolution.
        peaks = F.max_pool2d(ir_p1, kernel_size=3, stride=2, padding=1)
        return self.project(peaks)


class IRP2AverageResidual(IRP2PeakResidual):
    """Match the peak residual's weights and sampling grid using a local mean."""

    def forward(self, ir_p1):
        # Match the max-pool support at image boundaries by excluding padded cells.
        means = F.avg_pool2d(ir_p1, kernel_size=3, stride=2, padding=1, count_include_pad=False)
        return self.project(means)


class IRP2PairedBatchNorm(nn.BatchNorm2d):
    """Share affine weights while keeping independent statistics for raw and peak IR P2."""

    STATISTICS = ("running_mean", "running_var", "num_batches_tracked")

    def __init__(self, source):
        super().__init__(
            source.num_features, eps=source.eps, momentum=source.momentum,
            device=source.running_mean.device, dtype=source.running_mean.dtype,
        )
        for name in self.STATISTICS:
            self.register_buffer(f"peak_{name}", getattr(source, name).clone())
        self.load_state_dict(source.state_dict())

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # A single-route COCO BatchNorm initializes both routes from the same buffers.
        for name in self.STATISTICS:
            raw_key = f"{prefix}{name}"
            if raw_key in state_dict:
                state_dict.setdefault(f"{prefix}peak_{name}", state_dict[raw_key])
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x):
        raw, peak = x.chunk(2, dim=0)
        raw = super().forward(raw)
        momentum = self.momentum if self.momentum is not None else 0.0
        if self.training:
            self.peak_num_batches_tracked.add_(1)
            if self.momentum is None:
                momentum = 1.0 / float(self.peak_num_batches_tracked)
        peak = F.batch_norm(
            peak, self.peak_running_mean, self.peak_running_var, self.weight, self.bias,
            self.training, momentum, self.eps,
        )
        return torch.cat((raw, peak), dim=0)


class P3IRPeakConcatFusion(CrossLayerConcatFusion):
    """Fuse RGB P3 with the peak-enhanced copy of IR P2."""

    ir_stage = "p2_peak"
    uses_native_ir = True

    def __init__(self, rgb_channels, ir_channels, ir_p1_channels, ir_downsample_channels):
        super().__init__(rgb_channels, ir_channels)
        self.peak = IRP2PeakResidual(ir_p1_channels, ir_downsample_channels)

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("P3 peak fusion requires equal grids for RGB P3 and native IR P2")
        return super().forward(rgb, ir)


class P3IRGatedAlignmentFusion(P3IRAlignmentFusion):
    """Gate the alignment correction while retaining the original IR path."""

    def __init__(self, rgb_channels, ir_channels):
        super().__init__(rgb_channels, ir_channels)
        with torch.random.fork_rng(devices=[]):
            self.alignment_gate = nn.Conv2d(3 * rgb_channels, 1, 3, padding=1)
        nn.init.zeros_(self.alignment_gate.weight)
        nn.init.zeros_(self.alignment_gate.bias)

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("P3 gated alignment requires RGB P3 and native IR P2 on equal grids")
        ir = self.ir_project(ir)
        pair = torch.cat((rgb, ir), dim=1)
        # Keep the sampling result and the blend at full precision under AMP.
        original = ir.float() if ir.dtype in (torch.float16, torch.bfloat16) else ir
        aligned = self._sample_ir(original, self.offset(pair))
        correction = (aligned - original).to(ir.dtype)
        gate = self.alignment_gate(torch.cat((pair, correction), dim=1)).to(original.dtype).sigmoid()
        mixed = torch.lerp(original, aligned, gate).to(ir.dtype)
        return DirectConcatFusion.forward(self, rgb, mixed)


class P2NativeIRConcatFusion(CrossLayerConcatFusion):
    """Use the first native IR grid in the existing RGB P2 fusion."""

    ir_stage = "p1"
    uses_native_ir = True

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError("P2 concatenation requires RGB P2 and native IR P1 on equal grids")
        return super().forward(rgb, ir)
