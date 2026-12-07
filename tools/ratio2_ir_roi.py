"""Heat-guided, paired local rechecks on the 2:1 baseline detector."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchvision.ops import nms

from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import scale_boxes, xywh2xyxy


FIRE = 0


@dataclass(frozen=True)
class RGBRegion:
    """A crop on the paired RGB canvas. Both edges lie on native IR pixel boundaries."""

    x0: int
    y0: int
    x1: int
    y1: int
    hotspot_xy: tuple[int, int] | None = None


def _local_peak_scores(gray, min_contrast):
    background = F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4, count_include_pad=False)
    contrast = gray - background
    flat = contrast.flatten(1)
    median = flat.median(dim=1, keepdim=True).values
    mad = (flat - median).abs().median(dim=1, keepdim=True).values
    threshold = (median + 6 * mad).clamp_min(min_contrast)
    is_peak = contrast == F.max_pool2d(contrast, kernel_size=5, stride=1, padding=2)
    return flat.masked_fill(~(is_peak.flatten(1) & (flat >= threshold)), -torch.inf).reshape_as(gray)


def find_ir_regions(
    native_ir, max_rois=2, crop_scale=0.5, min_contrast=0.03, *, covered_by=None, content_bounds=None,
):
    """Find separated heat peaks in the valid image, excluding areas covered by reliable fire boxes."""
    batch, channels, height, width = native_ir.shape
    if channels != 3 or min(height, width) < 2:
        raise ValueError("Native IR must be N×3×H×W with H and W at least 2")
    if max_rois < 1 or not 0 < crop_scale < 1 or min_contrast <= 0:
        raise ValueError("ROI count and contrast must be positive, and crop scale must be between 0 and 1")

    crop_h = min(height - 1, max(1, round(height * crop_scale)))
    crop_w = min(width - 1, max(1, round(width * crop_scale)))
    gray = native_ir.float().mean(dim=1, keepdim=True).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    # The ROI stays on the original paired canvas, but padding must not influence
    # the heat-peak scores or the local background used to compute them.
    canvas_bounds = (0, 0, 2 * width, 2 * height)
    if content_bounds is None or all(bounds == canvas_bounds for bounds in content_bounds):
        scores = _local_peak_scores(gray, min_contrast)
    else:
        scores = torch.full_like(gray, -torch.inf)
        for index, (left, top, right, bottom) in enumerate(content_bounds):
            # Ignore IR cells whose 2x2 RGB support intersects the padding.
            xs = slice((left + 1) // 2, right // 2)
            ys = slice((top + 1) // 2, bottom // 2)
            valid = gray[index : index + 1, :, ys, xs]
            if valid.numel():
                scores[index : index + 1, :, ys, xs] = _local_peak_scores(valid, min_contrast)
    scores = scores.flatten(1)
    if covered_by is not None:
        for score, boxes in zip(scores, covered_by, strict=True):
            if not len(boxes):
                continue
            peaks = torch.where(score.isfinite())[0]
            # IR pixel centers mapped to the twice-as-wide RGB canvas.
            x = (2 * (peaks % width) + 1)[:, None]
            y = (2 * (peaks // width) + 1)[:, None]
            covered = (
                (boxes[:, 0] <= x) & (x <= boxes[:, 2])
                & (boxes[:, 1] <= y) & (y <= boxes[:, 3])
            ).any(dim=1)
            score[peaks[covered]] = -torch.inf

    x0 = (torch.arange(width, device=scores.device) - crop_w // 2).clamp(0, width - crop_w)
    y0 = (torch.arange(height, device=scores.device) - crop_h // 2).clamp(0, height - crop_h)
    pixels = crop_h * crop_w
    selected = []
    for _ in range(max_rois):
        values, indices = scores.max(dim=1)
        left = x0[indices % width]
        top = y0[indices // width]
        selected.append(torch.stack((left, top, torch.isfinite(values), indices), dim=1))
        overlap = (crop_w - (x0[None, :] - left[:, None]).abs()).clamp_min(0)[:, None, :] * (
            crop_h - (y0[None, :] - top[:, None]).abs()
        ).clamp_min(0)[:, :, None]
        # Suppress duplicate crops with IoU > 0.35, including clamped border crops.
        scores = scores.masked_fill((overlap.float() / (2 * pixels - overlap) > 0.35).flatten(1), -torch.inf)

    regions = [[] for _ in range(batch)]
    for round_regions in torch.stack(selected).cpu().tolist():
        for image_index, (left, top, valid, peak) in enumerate(round_regions):
            if valid:
                hotspot = None if covered_by is None else (2 * (peak % width) + 1, 2 * (peak // width) + 1)
                regions[image_index].append(
                    RGBRegion(left * 2, top * 2, (left + crop_w) * 2, (top + crop_h) * 2, hotspot)
                )
    return regions


def paired_crop(images, native_ir, image_index, region):
    """Zoom the RGB and native IR crops independently, keeping the detector input at 2:1."""
    height, width = images.shape[-2:]
    rgb = images[image_index : image_index + 1, 3:, region.y0 : region.y1, region.x0 : region.x1]
    ir = native_ir[
        image_index : image_index + 1, :, region.y0 // 2 : region.y1 // 2, region.x0 // 2 : region.x1 // 2
    ]
    rgb = F.interpolate(rgb, (height, width), mode="bilinear", align_corners=False)
    ir = F.interpolate(ir, (height // 2, width // 2), mode="bilinear", align_corners=False)
    # The regular model halves the packed IR using area interpolation.
    ir = F.interpolate(ir, (height, width), mode="nearest")
    return torch.cat((ir, rgb), dim=1)


def map_fire_boxes(local, region, canvas_size, max_area, *, image_geometry=None):
    """Map detections to canvas XYXY and filter small fires in the evaluation coordinates."""
    if not len(local):
        return local
    height, width = canvas_size
    local = local[torch.isfinite(local).all(dim=1) & (local[:, 5] == FIRE)].float()
    # A box crossing an internal crop edge is only partly seen by the local detector.
    # A true frame edge can be clipped in exactly the same way as a full-frame box.
    visible = (
        ((local[:, 0] >= 0) | (region.x0 == 0))
        & ((local[:, 1] >= 0) | (region.y0 == 0))
        & ((local[:, 2] <= width) | (region.x1 == width))
        & ((local[:, 3] <= height) | (region.y1 == height))
    )
    local = local[visible]
    local[:, 0:4:2].clamp_(0, width).mul_((region.x1 - region.x0) / width).add_(region.x0)
    local[:, 1:4:2].clamp_(0, height).mul_((region.y1 - region.y0) / height).add_(region.y0)
    boxes = local[:, :4]
    if image_geometry is not None:
        original_size, ratio_pad = image_geometry
        boxes = scale_boxes(canvas_size, boxes.clone(), original_size, ratio_pad)
    size = boxes[:, 2:] - boxes[:, :2]
    keep = (size > 0).all(dim=1) & (size.prod(dim=1) < max_area)
    if region.hotspot_xy is not None:
        point = local.new_tensor(region.hotspot_xy)
        keep &= ((local[:, :2] <= point) & (point <= local[:, 2:4])).all(dim=1)
    return local[keep]


def eligible_fire_boxes(baseline, candidates, protect_conf, replace_margin, merge_iou):
    """Return independent boxes and the best eligible replacement for each weak B fire."""
    fire_rows = torch.where(baseline[:, 5] == FIRE)[0]
    targets = fire_rows.new_full((len(candidates),), -1)
    if not len(fire_rows) or not len(candidates):
        return candidates, targets
    fire = baseline[fire_rows]
    overlap = box_iou(candidates[:, :4].float(), fire[:, :4].float())
    duplicates = overlap >= merge_iou
    new_rows = torch.where(~duplicates.any(dim=1))[0]
    # Ambiguous matches to multiple B boxes never replace one of them.
    can_replace = duplicates & (duplicates.sum(dim=1, keepdim=True) == 1)
    can_replace &= (fire[None, :, 4] < protect_conf) & (
        candidates[:, None, 4] >= fire[None, :, 4] + replace_margin
    )
    values, candidate_rows = candidates[:, 4:5].expand_as(overlap).masked_fill(~can_replace, -torch.inf).max(dim=0)
    has_replacement = torch.isfinite(values)
    chosen = torch.cat((new_rows, candidate_rows[has_replacement]))
    return candidates[chosen], torch.cat((targets[new_rows], fire_rows[has_replacement]))


def merge_fire_boxes(
    baseline, candidates, *, protect_conf=0.25, replace_margin=0.05, merge_iou=0.55, max_det=300, cap_stats=None,
):
    """Keep all B persons and protect reliable B fire boxes while admitting crop rescues."""
    candidates, targets = eligible_fire_boxes(baseline, candidates, protect_conf, replace_margin, merge_iou)
    if not len(candidates):
        return baseline, 0, 0

    # Only boxes eligible to survive the global B merge are allowed to suppress a neighbor.
    kept = nms(candidates[:, :4].float(), candidates[:, 4].float(), merge_iou)
    candidates, targets = candidates[kept].to(baseline.dtype), targets[kept]
    replace = targets >= 0
    replacement_rows = targets[replace]
    merged = baseline.clone()
    merged[replacement_rows] = candidates[replace]
    merged = torch.cat((merged, candidates[~replace]))
    added_count = len(candidates) - len(replacement_rows)
    if len(merged) <= max_det:
        return merged, added_count, len(replacement_rows)

    # Reserve B person and high-confidence fire slots. Weak B fire competes with local proposals.
    rank = merged[:, 4].clone()
    protected = (baseline[:, 5] != FIRE) | (baseline[:, 4] >= protect_conf)
    rank[:len(baseline)].masked_fill_(protected, torch.inf)
    kept = rank.argsort(descending=True, stable=True)[:max_det].sort().values
    replaced_count = int(torch.isin(replacement_rows, kept).sum())
    kept_additions = int((kept >= len(baseline)).sum())
    if cap_stats is not None:
        cap_stats["roi_candidates_rejected_by_cap"] += len(candidates) - kept_additions - replaced_count
    return merged[kept], kept_additions, replaced_count


def _content_bounds(canvas_size, original_size, ratio_pad):
    """Return the unpadded rectangle in RGB canvas coordinates."""
    height, width = canvas_size
    original_height, original_width = original_size
    (gain_y, gain_x), (left, top) = ratio_pad
    return (
        max(0, left), max(0, top),
        min(width, left + round(original_width * gain_x)),
        min(height, top + round(original_height * gain_y)),
    )


class IRROIPredictor:
    """Recheck a bounded number of IR-selected crops with a frozen 2:1 detector.

    Inputs are the regular normalized IR_RGB | VIS_RGB batch and its standard post-NMS
    detections. Returned detections remain in the baseline RGB canvas coordinates.
    """

    def __init__(
        self, model, *, max_rois=2, crop_scale=0.5, min_contrast=0.03, roi_conf=0.10, protect_conf=0.25,
        replace_margin=0.05, merge_iou=0.55, nms_iou=0.7, max_det=300, max_fire_area=1024.0, roi_model=None,
        uncovered_hotspot_only=False,
    ):
        if max_rois < 1 or max_det < 1 or not 0 < crop_scale < 1 or min_contrast <= 0 or max_fire_area <= 0:
            raise ValueError("ROI count, detection cap, contrast and area must be positive, and crop scale must be below 1")
        if not all(0 <= value <= 1 for value in (roi_conf, protect_conf, replace_margin, merge_iou, nms_iou)):
            raise ValueError("ROI confidence, protection, margin and IoU settings must lie in [0, 1]")
        self.model = roi_model if roi_model is not None else model
        self.max_rois = max_rois
        self.crop_scale = crop_scale
        self.min_contrast = min_contrast
        self.roi_conf = roi_conf
        self.protect_conf = protect_conf
        self.replace_margin = replace_margin
        self.merge_iou = merge_iou
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.max_fire_area = max_fire_area
        self.uncovered_hotspot_only = uncovered_hotspot_only
        self.stats = dict.fromkeys(
            ("frames", "roi_frames", "rois", "roi_forward_calls", "fire_added", "fire_replaced", "fire_evicted_by_cap"),
            0,
        )
        if self.uncovered_hotspot_only:
            self.stats["roi_candidates_rejected_by_cap"] = 0
        self.last_regions = []

    @torch.inference_mode()
    def __call__(self, images, baseline, *, image_geometry=None):
        if images.ndim != 4 or images.shape[1] != 6 or len(baseline) != len(images):
            raise ValueError("Expected a paired N×6×H×W batch and one detection tensor per image")
        height, width = images.shape[-2:]
        if height % 2 or width % 2 or min(height, width) < 4:
            raise ValueError("The paired canvas must have even dimensions of at least four pixels")
        native_ir = F.interpolate(images[:, :3], (height // 2, width // 2), mode="area")
        region_options = {}
        if self.uncovered_hotspot_only:
            region_options["covered_by"] = [
                prediction[(prediction[:, 5] == FIRE) & (prediction[:, 4] >= self.protect_conf), :4]
                for prediction in baseline
            ]
        if image_geometry is None:
            image_geometry = [None] * len(images)
        else:
            if len(image_geometry) != len(images):
                raise ValueError("Expected one original shape and letterbox transform per image")
            region_options["content_bounds"] = [
                _content_bounds((height, width), *geometry) for geometry in image_geometry
            ]
        self.last_regions = find_ir_regions(
            native_ir, self.max_rois, self.crop_scale, self.min_contrast, **region_options,
        )
        work = [(image_index, region) for image_index, regions in enumerate(self.last_regions) for region in regions]
        self.stats["frames"] += len(images)
        self.stats["roi_frames"] += sum(bool(regions) for regions in self.last_regions)
        self.stats["rois"] += len(work)
        if not work:
            return baseline

        candidates = [[] for _ in baseline]
        # Chunk across images to bound crop-forward memory even at larger validation batch sizes.
        for start in range(0, len(work), 4):
            chunk = work[start : start + 4]
            crops = torch.cat([paired_crop(images, native_ir, index, region) for index, region in chunk])
            raw = self.model(crops)
            decoded = raw[0] if isinstance(raw, (tuple, list)) else raw
            if not isinstance(decoded, torch.Tensor) or decoded.ndim != 3 or decoded.shape[:2] != (len(chunk), 6):
                raise ValueError("The ROI detector must return decoded [batch, 6, anchors] fire/person predictions")
            self.stats["roi_forward_calls"] += 1
            for (index, region), prediction in zip(chunk, decoded, strict=True):
                fire = prediction[4] > self.roi_conf
                boxes = xywh2xyxy(prediction[:4, fire].T.float())
                scores = prediction[4, fire].float().unsqueeze(1)
                local = torch.cat((boxes, scores, torch.zeros_like(scores)), dim=1)
                mapped = map_fire_boxes(
                    local, region, (height, width), self.max_fire_area, image_geometry=image_geometry[index],
                )
                mapped, _ = eligible_fire_boxes(
                    baseline[index], mapped, self.protect_conf, self.replace_margin, self.merge_iou,
                )
                if len(mapped):
                    # Take the top slots only after geometry and B-overlap checks.
                    kept = nms(mapped[:, :4], mapped[:, 4], self.nms_iou)
                    candidates[index].append(mapped[kept[:20]])

        results = []
        for current, proposed in zip(baseline, candidates):
            if not proposed:
                results.append(current)
                continue
            merged, added, replaced = merge_fire_boxes(
                current, torch.cat(proposed), protect_conf=self.protect_conf, replace_margin=self.replace_margin,
                merge_iou=self.merge_iou, max_det=self.max_det,
                cap_stats=self.stats if self.uncovered_hotspot_only else None,
            )
            self.stats["fire_added"] += added
            self.stats["fire_replaced"] += replaced
            self.stats["fire_evicted_by_cap"] += len(current) + added - len(merged)
            results.append(merged)
        return results
