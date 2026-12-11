"""Isolated opt-in dual-stream model and small-fire regression loss."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from tools.ratio2_lab.fusion import Interaction, StageAlign, StageGate, StageMix, resize
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.fusion_ratio2_extensions import (
    CrossLayerP3ProductFusion,
    IRP2AverageResidual,
    IRP2PairedBatchNorm,
    IRP2PeakResidual,
)
from ultralytics.nn.tasks import DualStreamDetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou


NATIVE = {"p2": "p1", "p3": "p2", "p4": "p3", "p5": "p4"}


class SmallFireBoxLoss(BboxLoss):
    """Add CIoU weight for matched fire boxes below 32 squared RGB input pixels."""

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        iou_loss, dfl_loss = super().forward(
            pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask
        )
        target = target_bboxes[fg_mask].float()
        scores = target_scores[fg_mask]
        stride = self.anchor_stride.expand_as(fg_mask)[fg_mask]
        area = (target[:, 2:] - target[:, :2]).prod(1) * stride.square()
        small = (area < 1024) & (scores.argmax(1) == 0)
        selected_iou = bbox_iou(pred_bboxes[fg_mask][small].float(), target[small], xywh=False, CIoU=True)
        extra = ((1 - selected_iou) * scores[small].sum(-1, keepdim=True)).sum() / target_scores_sum
        return iou_loss + 0.5 * extra, dfl_loss


class SmallFireDetectionLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.bbox_loss = SmallFireBoxLoss(self.reg_max).to(self.device)

    def __call__(self, preds, batch):
        feats = preds[1] if isinstance(preds, tuple) else preds
        self.bbox_loss.anchor_stride = torch.cat([
            x.new_full((x.shape[-2] * x.shape[-1],), float(stride), dtype=torch.float32)
            for x, stride in zip(feats, self.stride, strict=True)
        ])
        return super().__call__(preds, batch)


class LabDetector(DualStreamDetectionModel):
    def __init__(self, cfg, **kwargs):
        config = deepcopy(cfg)
        options = config.pop("ratio2_lab", {})
        super().__init__(config, **kwargs)
        self.yaml["ratio2_lab"] = deepcopy(options)
        self.lab_options = options
        self.use_aux_head = False

        if any(layer.f != -1 for net in (self.backbone_rgb, self.backbone_ir) for layer in net):
            raise ValueError("Lab variants require the sequential Protocol A YOLOv8n backbones.")
        self.lab_interactions = nn.ModuleDict()
        for stage, mode in options.get("interaction", {}).items():
            ir_stage = self.interaction_source(stage, mode)
            self.lab_interactions[stage] = Interaction(self.channels(stage), self.channels(ir_stage, ir=True), mode)
        self.lab_gate = StageGate(self.channels(options["gate"])) if "gate" in options else None
        self.lab_mix = StageMix(self.channels("p4"), self.channels("p4", ir=True), options["mix"] == "dynamic") \
            if "mix" in options else None
        self.lab_align = StageAlign(self.channels("p4"), options["align"] == "gated") if "align" in options else None
        self.lab_peak = None
        self.peak_index = None
        self.local_peak = False
        if "peak" in options:
            peak = options["peak"]
            self.peak_index = {
                "p1": self.IR_P1_LAYER,
                "p2": self.IR_P2_DOWNSAMPLE_LAYER,
                "p3": self.FUSION_LAYER_INDICES["p2"] + 1,
            }[peak["stage"]]
            conv = self.backbone_ir[self.peak_index].conv
            if conv.kernel_size != (3, 3) or conv.stride != (2, 2) or conv.padding != (1, 1):
                raise ValueError("Pool residual and baseline stride-2 convolution must share sampling centers.")
            residual_type = IRP2PeakResidual if peak["mode"] == "max" else IRP2AverageResidual
            self.lab_peak = residual_type(conv.in_channels, conv.out_channels)
            self.local_peak = peak["local"]
            if self.local_peak:
                end = self.FUSION_LAYER_INDICES["p3"]
                if self.peak_index >= end or getattr(self.fusion_convs["p4"], "ir_stage", None) != "p3":
                    raise ValueError("Local peak injection requires the native IR P3 to RGB P4 route.")
                for layer in self.backbone_ir[self.peak_index + 1 : end + 1].modules():
                    if isinstance(layer, Conv):
                        layer.bn = IRP2PairedBatchNorm(layer.bn)

    def channels(self, stage, *, ir=False):
        net = self.backbone_ir if ir else self.backbone_rgb
        index = self.IR_P1_LAYER if stage == "p1" else self.FUSION_LAYER_INDICES[stage]
        return self._get_layer_out_channels(net[index])

    @staticmethod
    def interaction_source(stage, mode):
        return stage if mode.startswith("block") else NATIVE[stage]

    def init_criterion(self):
        criterion = super().init_criterion()
        if self.lab_options.get("small_box"):
            criterion.main_criterion = SmallFireDetectionLoss(self)
        return criterion

    def fuse(self, verbose=True):
        # A single fused convolution cannot represent both sets of running statistics.
        if self.local_peak:
            return self
        return super().fuse(verbose)

    def _forward_both_backbones(self, x_rgb, x_ir):
        if not hasattr(self, "lab_options") or self.lab_peak is None:
            return super()._forward_both_backbones(x_rgb, x_ir)

        ir_features, rgb_features = {}, {}
        indices = {v: k for k, v in self.FUSION_LAYER_INDICES.items()}
        for i, layer in enumerate(self.backbone_rgb):
            x_rgb = layer(x_rgb)
            if i in indices:
                rgb_features[indices[i]] = x_rgb

        local = None
        for i, layer in enumerate(self.backbone_ir):
            if i == self.peak_index:
                raw = layer(x_ir)
                enhanced = raw + self.lab_peak(x_ir)
                x_ir = raw if self.local_peak else enhanced
                if self.local_peak:
                    local = enhanced
            elif local is not None:
                x_ir, local = layer(torch.cat((x_ir, local), dim=0)).chunk(2, dim=0)
            else:
                x_ir = layer(x_ir)
            if i == self.IR_P1_LAYER:
                ir_features["p1"] = x_ir
            if i in indices:
                stage = indices[i]
                ir_features[stage] = x_ir
                if stage == "p3" and local is not None:
                    ir_features["p3_local"] = local
                    local = None
        return rgb_features, ir_features

    def _fuse_stage(self, stage, rgb, ir_features):
        base = self.fusion_convs[stage]
        ir_stage = getattr(base, "ir_stage", stage)
        if self.local_peak and stage == "p4":
            ir_stage = "p3_local"
        ir = ir_features[ir_stage]
        rgb_size = rgb.shape[-2:]
        if not getattr(base, "uses_native_ir", False):
            ir = resize(ir, rgb_size)
        if stage == "p3" and self.lab_options.get("blur_main"):
            ir = F.avg_pool2d(F.pad(ir, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        if isinstance(base, CrossLayerP3ProductFusion):
            return base(rgb, ir, ir_features[base.interaction_ir_stage])
        interaction = stage in self.lab_interactions
        gate = self.lab_options.get("gate") == stage
        transform_p4 = stage == "p4" and (self.lab_mix is not None or self.lab_align is not None)
        if not (interaction or gate or transform_p4):
            return base(rgb, ir)

        if hasattr(base, "ir_project"):
            ir = base.ir_project(ir)
        if ir.shape != rgb.shape:
            raise ValueError(f"Main RGB/IR projection is incompatible at {stage}.")
        if gate:
            ir = self.lab_gate(rgb, ir)
        if stage == "p4":
            if self.lab_mix is not None:
                ir = self.lab_mix(rgb, ir, ir_features["p4"])
            if self.lab_align is not None:
                ir = self.lab_align(rgb, ir)
        projected = base.project[0](torch.cat((rgb, ir), dim=1))
        if interaction:
            branch = self.lab_interactions[stage]
            source = self.interaction_source(stage, branch.mode)
            projected = projected + branch(rgb, ir_features[source])
        return base.project[2](base.project[1](projected))

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        if not hasattr(self, "lab_options"):
            return super()._predict_once(x, profile, visualize, embed)
        if x.shape[1] != 6:
            raise ValueError("Expected paired input [IR RGB channels, visible RGB channels].")
        ir, rgb = x[:, :3], x[:, 3:]
        if self.resolution_ratio == 2:
            height, width = ir.shape[-2:]
            if height % 2 or width % 2:
                raise ValueError("2:1 mode requires even input height and width.")
            ir = F.interpolate(ir, (height // 2, width // 2), mode="area")
        rgb_features, ir_features = self._forward_both_backbones(rgb, ir)
        y = [None] * (max(self.FUSION_LAYER_INDICES.values()) + 1)
        for stage, index in self.FUSION_LAYER_INDICES.items():
            y[index] = self._fuse_stage(stage, rgb_features[stage], ir_features)
        x = y[self.FUSION_LAYER_INDICES["p5"]]
        for layer in self.head:
            if layer.f != -1:
                x = y[layer.f] if isinstance(layer.f, int) else [x if j == -1 else y[j] for j in layer.f]
            x = layer(x)
            y.append(x if layer.i in self.save else None)
        return x
