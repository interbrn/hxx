"""Replay archived detections with Ultralytics matching and AP integration.

Area metrics extend the project's Ultralytics evaluator. Matching is performed
against all ground truth first. A prediction matched to an out-of-range target
is ignored for that IoU threshold. An unmatched prediction is included only if
its own area is in range. The all-area case must reproduce ap_per_class exactly.
"""

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou, compute_ap


IOU_THRESHOLDS = torch.linspace(0.5, 0.95, 10)
AREA_RANGES = {
    "all": (0, float("inf")),
    "tiny": (0, 16**2),
    "small": (16**2, 32**2),
    "small_combined": (0, 32**2),
    "medium": (32**2, 96**2),
    "large": (96**2, float("inf")),
}
CLASS_NAMES = {1: "fire", 2: "person"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def xyxy(records):
    boxes = torch.tensor([record["bbox"] for record in records], dtype=torch.float32).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def matched_targets(predicted_classes, target_classes, overlaps):
    """Return GT indices using the repository's exact greedy matching order."""
    masked = overlaps * (target_classes[:, None] == predicted_classes)
    masked = masked.numpy()
    matched = np.full((len(predicted_classes), len(IOU_THRESHOLDS)), -1, dtype=np.int64)
    for column, threshold in enumerate(IOU_THRESHOLDS.tolist()):
        matches = np.array(np.nonzero(masked >= threshold)).T
        if len(matches) > 1:
            matches = matches[masked[matches[:, 0], matches[:, 1]].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        if len(matches):
            matched[matches[:, 1], column] = matches[:, 0]

    official = BaseValidator.match_predictions(
        SimpleNamespace(iouv=IOU_THRESHOLDS), predicted_classes, target_classes, overlaps
    ).numpy()
    assert np.array_equal(matched >= 0, official), "GT-index tracking changed Ultralytics matching"
    return matched


def average_precision(correct, ignored, confidences, prediction_classes, target_classes):
    """Use Ultralytics compute_ap, retaining its global confidence sort order."""
    order = np.argsort(-confidences)
    correct = correct[order]
    ignored = ignored[order]
    prediction_classes = prediction_classes[order]
    values = {}
    for category in np.unique(target_classes):
        label_count = int(np.count_nonzero(target_classes == category))
        same_category = prediction_classes == category
        scores = np.zeros(len(IOU_THRESHOLDS))
        for column in range(len(IOU_THRESHOLDS)):
            valid = same_category & ~ignored[:, column]
            if not np.any(valid):
                continue
            true_positives = correct[valid, column].cumsum()
            false_positives = (~correct[valid, column]).cumsum()
            recall = true_positives / (label_count + 1e-16)
            precision = true_positives / (true_positives + false_positives)
            scores[column] = compute_ap(recall, precision)[0]
        values[int(category)] = scores
    return values


def evaluate(ground_truth, predictions):
    annotations = defaultdict(list)
    by_image = defaultdict(list)
    image_ids = {image["id"] for image in ground_truth["images"]}
    for annotation in ground_truth["annotations"]:
        assert annotation.get("iscrowd", 0) == 0, "Project evaluator expects non-crowd annotations"
        annotations[annotation["image_id"]].append(annotation)
    for prediction in predictions:
        assert prediction["image_id"] in image_ids
        assert prediction["category_id"] in CLASS_NAMES
        by_image[prediction["image_id"]].append(prediction)

    # JSON exports retain the validator's per-image prediction order.
    image_order = list(by_image) + [image for image in image_ids if image not in by_image]
    confidence_parts = []
    class_parts = []
    target_classes = []
    target_areas = []
    matched_area_parts = []
    prediction_area_parts = []
    correct_parts = []
    for image in image_order:
        truth = annotations[image]
        detections = by_image[image]
        gt_classes = torch.tensor([item["category_id"] for item in truth], dtype=torch.int64)
        pred_classes = torch.tensor([item["category_id"] for item in detections], dtype=torch.int64)
        areas = np.array([item.get("area", item["bbox"][2] * item["bbox"][3]) for item in truth])
        target_classes.extend(gt_classes.tolist())
        target_areas.extend(areas.tolist())
        if not detections:
            continue
        overlaps = box_iou(xyxy(truth), xyxy(detections))
        matches = matched_targets(pred_classes, gt_classes, overlaps)
        matched_areas = np.full(matches.shape, np.nan)
        positive = matches >= 0
        matched_areas[positive] = areas[matches[positive]]
        confidence_parts.append(np.array([item["score"] for item in detections]))
        class_parts.append(pred_classes.numpy())
        correct_parts.append(positive)
        matched_area_parts.append(matched_areas)
        prediction_area_parts.append(np.array([item["bbox"][2] * item["bbox"][3] for item in detections]))

    confidence = np.concatenate(confidence_parts) if confidence_parts else np.empty(0)
    classes = np.concatenate(class_parts) if class_parts else np.empty(0, dtype=int)
    correct = np.concatenate(correct_parts) if correct_parts else np.empty((0, 10), dtype=bool)
    matched_area = np.concatenate(matched_area_parts) if matched_area_parts else np.empty((0, 10))
    predicted_area = np.concatenate(prediction_area_parts) if prediction_area_parts else np.empty(0)
    target_classes = np.array(target_classes, dtype=int)
    target_areas = np.array(target_areas)

    rows = []
    for area_name, (lower, upper) in AREA_RANGES.items():
        selected_targets = (target_areas >= lower) & (target_areas < upper)
        matched_in_range = correct & (matched_area >= lower) & (matched_area < upper)
        prediction_in_range = (predicted_area >= lower) & (predicted_area < upper)
        ignored = (correct & ~matched_in_range) | (~correct & ~prediction_in_range[:, None])
        values = average_precision(
            matched_in_range, ignored, confidence, classes, target_classes[selected_targets]
        )
        if area_name == "all" and len(predictions):
            reference = ap_per_class(correct, confidence, classes, target_classes)
            for index, category in enumerate(reference[6]):
                assert np.allclose(values[int(category)], reference[5][index], rtol=0, atol=1e-12)
        for category, scores in values.items():
            rows.append({
                "class": CLASS_NAMES[category], "area": area_name,
                "n": int(np.count_nonzero(target_classes[selected_targets] == category)),
                "AP": float(scores.mean() * 100), "AP50": float(scores[0] * 100),
                "AP75": float(scores[5] * 100),
            })
        if values:
            scores = np.stack(list(values.values())).mean(axis=0)
            rows.append({
                "class": "overall", "area": area_name, "n": int(selected_targets.sum()),
                "AP": float(scores.mean() * 100), "AP50": float(scores[0] * 100),
                "AP75": float(scores[5] * 100),
            })
    return rows
