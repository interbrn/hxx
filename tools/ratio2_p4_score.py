"""Fit an infrared P4 fire-score sidecar around the frozen Protocol A B detector."""

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.ratio2_complement_runtime import EVAL_CONF, check_cuda_visibility, configure_cuda_visibility


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path, help="Parent of the archived B run.")
    parser.add_argument("--output", required=True, type=Path, help="A new .pt sidecar path.")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--init-only", action="store_true", help="Save an identity sidecar without training.")
    action.add_argument("--train", action="store_true", help="Fit on the original B train list only.")
    parser.add_argument("--device", default="cpu", help="For an already masked GPU, use cuda:0.")
    parser.add_argument("--gpu-uuid", help="Full physical GPU UUID. Defaults to CPU.")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="Bound the number of optimization steps for a smoke run.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output path.")
    if (
        min(args.epochs, args.batch) < 1 or args.workers < 0
        or (args.max_steps is not None and args.max_steps < 1)
        or not math.isfinite(args.lr) or args.lr <= 0
    ):
        parser.error("Provide positive epochs/batch/learning rate/max steps and nonnegative workers.")
    if args.allow_shared_gpu and not args.gpu_uuid:
        parser.error("--allow-shared-gpu requires --gpu-uuid.")
    if args.gpu_uuid and args.device != "cpu":
        parser.error("Choose either --gpu-uuid or --device.")
    try:
        cpu = not args.gpu_uuid and args.device.split(":", 1)[0] == "cpu"
        configure_cuda_visibility(args.gpu_uuid, args.allow_shared_gpu, cpu=cpu)
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    CLI_ARGS = parse_args()

# Ultralytics can query the CUDA device at import time.
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from tools.ratio2_ab_diagnostics import load_data  # noqa: E402
from tools.run_ratio2_extensions import sha256, verify_data_contract  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data import build_dataloader, build_yolo_dataset  # noqa: E402
from ultralytics.nn.tasks import DualStreamDetectionModel, attempt_load_one_weight  # noqa: E402
from ultralytics.utils.metrics import box_iou  # noqa: E402
from ultralytics.utils.ops import xywh2xyxy  # noqa: E402


SIDE_CAR_VERSION = 1
FIRE_ID = 0
FIRE_SCORE = 4 + FIRE_ID
DETECTION_STRIDES = (4, 8, 16, 32)
SCORE_LEVELS = 2
LOGIT_LIMIT = 1.0
POSITIVE_IOU = 0.50
MIN_BASE_LOGIT = math.log(EVAL_CONF / (1 - EVAL_CONF)) - LOGIT_LIMIT


def b_detector(model):
    """Unwrap the native detector from a PyTorch AutoBackend when needed."""
    base = model if isinstance(model, DualStreamDetectionModel) else getattr(model, "model", None)
    if (
        not isinstance(base, DualStreamDetectionModel)
        or base.resolution_ratio != 2
        or base.fusion_type != "cross_layer_concat"
        or base.yaml.get("blur_ir_p2", False)
    ):
        raise ValueError("B_P4_score requires the archived, unblurred 2:1 B detector.")
    head = base.model[-1]
    if (
        tuple(head.stride.tolist()) != DETECTION_STRIDES
        or tuple(base.names[i] for i in range(head.nc)) != ("fire", "person")
        or head.end2end
        or head.export
    ):
        raise ValueError("Expected the native B head with fire/person at strides 4/8/16/32.")
    return base


def capture_b_output(model, base, images):
    """Read the original YOLO output and native IR P4 in a single frozen pass."""
    if base.training or images.ndim != 4 or images.shape[1] != 6 or not images.is_floating_point():
        raise ValueError("Expected B in eval mode and a normalized [B, 6, H, W] paired tensor.")
    layer = base.backbone_ir[base.FUSION_LAYER_INDICES["p4"]]
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output)

    with layer.register_forward_hook(capture), torch.no_grad():
        output = model(images)
    if len(captured) != 1 or not isinstance(output, (tuple, list)) or len(output) != 2:
        raise RuntimeError("Expected one native IR P4 feature and B's decoded/raw two-part output.")
    raw_levels = output[1]
    head = base.model[-1]
    if len(raw_levels) != len(DETECTION_STRIDES):
        raise RuntimeError("B's decoded output and detection levels do not match.")
    scores = tuple(raw[:, 4 * head.reg_max:] for raw in raw_levels[:SCORE_LEVELS])
    return output, captured[0], scores


class P4ScoreHead(nn.Module):
    """Use coarse native thermal context to add a bounded fire-only logit delta."""

    def __init__(self, in_channels):
        super().__init__()
        width = 16
        self.context = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1), nn.SiLU())
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width + 2, width, 1), nn.SiLU(), nn.Conv2d(width, 1, 1))
            for _ in range(SCORE_LEVELS)
        )
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, ir_p4, local_scores):
        context = self.context(ir_p4.float())
        corrections = []
        for head, scores in zip(self.heads, local_scores, strict=True):
            upsampled = F.interpolate(context, size=scores.shape[-2:], mode="bilinear", align_corners=False)
            # Retain local B evidence so a coarse cell does not impose a uniform adjustment.
            correction = head(torch.cat((upsampled, scores.float().sigmoid()), dim=1))
            corrections.append(LOGIT_LIMIT * correction.tanh().flatten(1))
        return torch.cat(corrections, dim=1)


def flatten_fire_logits(scores):
    return torch.cat([level[:, FIRE_ID].flatten(1) for level in scores], dim=1).float()


class P4ScorePredictor:
    """Restore a sidecar and return stock-compatible decoded predictions for B."""

    def __init__(self, model, sidecar_path):
        self.model = model
        self.base = b_detector(model)
        self.base.eval().requires_grad_(False)
        payload = torch.load(sidecar_path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != SIDE_CAR_VERSION:
            raise ValueError("Unsupported B_P4_score sidecar format.")
        if sha256(self.base.pt_path) != payload.get("base_sha256"):
            raise ValueError("The B checkpoint differs from the sidecar's training checkpoint.")
        self.sidecar = make_sidecar(self.base).to(next(self.base.parameters()).device).eval()
        self.sidecar.load_state_dict(payload["state_dict"], strict=True)

    @torch.no_grad()
    def predict_with_base(self, images):
        original, p4, scores = capture_b_output(self.model, self.base, images)
        correction = self.sidecar(p4, scores)
        updated = (flatten_fire_logits(scores) + correction).sigmoid()
        affected = original[0][:, FIRE_SCORE, :correction.shape[1]]
        updated = torch.where(correction == 0, affected, updated.to(affected.dtype))
        if torch.equal(updated, affected):
            return original, original
        decoded = original[0].clone()
        decoded[:, FIRE_SCORE, :correction.shape[1]].copy_(updated)
        result = (decoded, original[1]) if isinstance(original, tuple) else [decoded, original[1]]
        return original, result

    def __call__(self, images):
        return self.predict_with_base(images)[1]


def make_sidecar(base):
    layer = base.backbone_ir[base.FUSION_LAYER_INDICES["p4"]]
    return P4ScoreHead(base._get_layer_out_channels(layer))


@torch.no_grad()
def fire_quality_targets(decoded, batch, size):
    """Label frozen candidates with their best decoded-box IoU to a real fire box."""
    height, width = size
    boxes = xywh2xyxy(decoded.float().transpose(1, 2))
    labels = batch["bboxes"].to(boxes.device, dtype=torch.float32)
    labels = xywh2xyxy(labels * boxes.new_tensor((width, height, width, height)))
    images = batch["batch_idx"].to(boxes.device).reshape(-1)
    fire = batch["cls"].to(boxes.device).reshape(-1) == FIRE_ID
    quality = boxes.new_zeros(boxes.shape[:2])
    for idx, image_boxes in enumerate(boxes):
        targets = labels[(images == idx) & fire]
        if targets.numel():
            quality[idx] = box_iou(image_boxes, targets).amax(dim=1)
    return quality


def score_loss(base_logits, correction, quality):
    """Supervise candidates that can reach the AP pool within the allowed logit delta."""
    reachable = base_logits > MIN_BASE_LOGIT
    base_logits = base_logits[reachable]
    delta = correction[reachable]
    quality = quality[reachable]
    foreground = quality >= POSITIVE_IOU
    targets = torch.where(foreground, quality, 0.0)
    weights = torch.where(foreground, 1.0, base_logits.sigmoid().square())
    losses = F.binary_cross_entropy_with_logits(base_logits + delta, targets, reduction="none")
    return (losses * weights).sum() / weights.sum().clamp_min(1) + 0.01 * correction.square().mean()


def load_archive(reference):
    run = reference / "B"
    manifest = json.loads((run / "experiment_manifest.json").read_text(encoding="utf-8"))
    archive = json.loads((reference / "comparison_manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment"] != "ratio2_cross_layer_concat":
        raise ValueError("The reference must point to the archived B run's parent directory.")
    data = load_data(reference / "B_data.yaml", Path(manifest["data_root"]))
    verify_data_contract(data, manifest["resolved_data"])
    fingerprints = {f"{split}_list_sha256": sha256(data[split]) for split in ("train", "val")}
    if any(archive[key] != value for key, value in fingerprints.items()):
        raise ValueError("The current split lists do not match the archived B lists.")
    train_rows, val_rows = (
        set(Path(data[split]).read_text(encoding="utf-8").splitlines()) for split in ("train", "val")
    )
    if train_rows & val_rows:
        raise ValueError("B training and internal validation lists overlap.")
    weights = run / "weights/best.pt"
    return weights, data, {"base_sha256": sha256(weights), **fingerprints}


def fit_sidecar(base, sidecar, data, args, device):
    """Train on B's archived train list only, with deterministic evaluation-style transforms."""
    cfg = get_cfg(overrides={"imgsz": data["img_size"], "rect": False, "cache": False})
    dataset = build_yolo_dataset(cfg, data["train"], args.batch, data, mode="val", stride=32)
    train_count = sum(bool(line.strip()) for line in Path(data["train"]).read_text(encoding="utf-8").splitlines())
    if len(dataset) != train_count:
        raise ValueError("The paired loader did not retain all archived training images.")
    loader = build_dataloader(dataset, args.batch, args.workers, shuffle=True, rank=-1)
    optimizer = torch.optim.AdamW(sidecar.parameters(), lr=args.lr)
    step = 0
    for epoch in range(args.epochs):
        loss_sum = 0.0
        remaining = None if args.max_steps is None else args.max_steps - step
        for batch in islice(loader, remaining):
            images = batch["img"].to(device, dtype=torch.float32, non_blocking=True) / 255.0
            output, p4, scores = capture_b_output(base, base, images)
            correction = sidecar(p4, scores)
            target_boxes = output[0][:, :4, :correction.shape[1]]
            quality = fire_quality_targets(target_boxes, batch, images.shape[-2:])
            loss = score_loss(flatten_fire_logits(scores), correction, quality)
            if not torch.isfinite(loss):
                raise RuntimeError("B_P4_score received a non-finite training loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            step += 1
        steps_this_epoch = min(len(loader), remaining) if remaining is not None else len(loader)
        if steps_this_epoch:
            print(f"epoch={epoch + 1} steps={step} train_loss={loss_sum / steps_this_epoch:.6f}", flush=True)
        if args.max_steps is not None and step >= args.max_steps:
            break
    return step


def main(args):
    if args.gpu_uuid:
        check_cuda_visibility(args.gpu_uuid, torch.cuda.device_count())
        device = torch.device("cuda:0")
    else:
        device = torch.device(args.device)
    torch.manual_seed(args.seed)
    weights, data, fingerprints = load_archive(args.reference_run.resolve())
    model, _ = attempt_load_one_weight(str(weights), device=device, fuse=True)
    base = b_detector(model).eval().requires_grad_(False)
    sidecar = make_sidecar(base).to(device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".p4-score-", dir=args.output.parent) as scratch:
        staging = Path(scratch)
        data = {**data, "cache_dir": str(staging / "cache")}
        steps = fit_sidecar(base, sidecar, data, args, device) if args.train else 0
        payload = {
            "format_version": SIDE_CAR_VERSION,
            **fingerprints,
            "trained_steps": steps,
            "reference_run": str(args.reference_run.resolve()),
            "fit": {
                "epochs": args.epochs, "seed": args.seed, "batch": args.batch, "lr": args.lr,
                "workers": args.workers, "max_steps": args.max_steps, "device": str(device),
                "gpu_uuid": args.gpu_uuid, "shared_gpu": args.allow_shared_gpu,
                "loss": "reachable_iou_bce", "min_eval_conf": EVAL_CONF,
            },
            "state_dict": {key: value.detach().cpu() for key, value in sidecar.state_dict().items()},
        }
        staged_weights = staging / "weights.pt"
        torch.save(payload, staged_weights)
        os.link(staged_weights, args.output)  # Publish the complete file without overwriting an existing run.
    print(f"B_P4_score sidecar: {args.output.resolve()} (trained_steps={steps})", flush=True)


if __name__ == "__main__":
    main(CLI_ARGS)
