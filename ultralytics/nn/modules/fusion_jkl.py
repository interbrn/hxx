"""Native-grid cross-layer concatenation for the 2:1 multiscale experiments."""

from .cross_layer_concat import CrossLayerConcatFusion


class NativeCrossLayerConcatFusion(CrossLayerConcatFusion):
    """Use B's projection and concatenation on a configured native infrared stage."""

    uses_native_ir = True

    def __init__(self, rgb_channels, ir_channels, ir_stage):
        super().__init__(rgb_channels, ir_channels)
        self.ir_stage = ir_stage

    def forward(self, rgb, ir):
        if rgb.shape[-2:] != ir.shape[-2:]:
            raise ValueError(
                f"Native IR {self.ir_stage} fusion requires equal grids, "
                f"got RGB {tuple(rgb.shape[-2:])} and IR {tuple(ir.shape[-2:])}"
            )
        return super().forward(rgb, ir)
