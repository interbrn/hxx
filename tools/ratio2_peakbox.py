"""Use a matched B_peak box to refine a small L fire detection."""

import torch

from tools.ratio2_ab_diagnostics import FIRE_CONF
from tools.ratio2_complement_runtime import EVAL_IOU
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import scale_boxes


FIRE = 0
MIN_PAIR_IOU = 0.50
MIN_L_AREA = 256
MAX_L_AREA = 1024


def _scored_fire_rows(predictions, native_boxes):
    sizes = native_boxes[:, 2:] - native_boxes[:, :2]
    return torch.where(
        (predictions[:, 5] == FIRE)
        & (predictions[:, 4] >= FIRE_CONF)
        & torch.isfinite(predictions).all(dim=1)
        & (sizes > 0).all(dim=1)
    )[0]


def replace_peakbox_coordinates(detections, peak, image_size, original_size, ratio_pad, *, nms_iou=EVAL_IOU):
    """Pair confident fire boxes by descending IoU without undoing full-frame NMS."""
    if not len(detections) or not len(peak):
        return detections, 0
    l_boxes = scale_boxes(image_size, detections[:, :4].float().clone(), original_size, ratio_pad)
    peak_boxes = scale_boxes(image_size, peak[:, :4].float().clone(), original_size, ratio_pad)
    l_rows = _scored_fire_rows(detections, l_boxes)
    peak_rows = _scored_fire_rows(peak, peak_boxes)
    if not len(l_rows) or not len(peak_rows):
        return detections, 0

    l_boxes = l_boxes[l_rows]
    areas = (l_boxes[:, 2:] - l_boxes[:, :2]).prod(dim=1)
    pairs = box_iou(l_boxes, peak_boxes[peak_rows]).flatten()
    valid = torch.where(pairs >= MIN_PAIR_IOU)[0]
    ranked = valid[pairs[valid].argsort(descending=True, stable=True)].tolist()
    small = ((areas >= MIN_L_AREA) & (areas < MAX_L_AREA)).tolist()

    used_l, used_peak = set(), set()
    target, source = [], []
    for pair in ranked:
        l_index, peak_index = divmod(pair, len(peak_rows))
        if l_index in used_l or peak_index in used_peak:
            continue
        used_l.add(l_index)
        used_peak.add(peak_index)
        if small[l_index]:
            target.append(l_index)
            source.append(peak_index)
    if not target:
        return detections, 0

    target_rows = l_rows[target]
    donor_boxes = peak[peak_rows[source], :4].to(detections.dtype)
    # Check against every post-NMS fire row, including detections below the pairing threshold.
    # Check in canvas coordinates, matching NMS, and include previously accepted swaps.
    geometry = detections[:, :4].detach().float().cpu().clone()
    is_fire = (detections[:, 5] == FIRE).cpu()
    accepted = []
    for index, (row, donor) in enumerate(zip(target_rows.tolist(), donor_boxes.detach().float().cpu(), strict=True)):
        prior, proposed = box_iou(torch.stack((geometry[row], donor)), geometry)
        duplicates = is_fire & (proposed > nms_iou) & (prior <= nms_iou)
        duplicates[row] = False
        if not duplicates.any():
            geometry[row] = donor
            accepted.append(index)

    if not accepted:
        return detections, 0
    corrected = detections.clone()
    corrected[target_rows[accepted], :4] = donor_boxes[accepted]
    return corrected, len(accepted)
