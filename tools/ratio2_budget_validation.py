"""Compare two frozen Protocol A VAL checkpoints under the same class-wise FP budgets."""

import argparse
import itertools
from pathlib import Path

import torch

from tools.ratio2_ab_diagnostics import (
    FIRE_CONF,
    MATCH_IOU,
    SMALL_AREA,
    FireDiagnosticsValidator,
    YOLO,
    load_data,
    write_json,
    write_validation_results,
)
from tools.ratio2_complement_runtime import EVAL_CONF, EVAL_IOU, MAX_DET
from ultralytics.utils.metrics import box_iou


def match_by_confidence(predictions, truth, targets):
    """Keep the same confidence-first, one-to-one IoU matching as the fire diagnostics."""
    scores = predictions[:, 4].tolist()
    if not len(truth):
        return [(score, 1, 0) for score in scores]
    overlaps = box_iou(predictions[:, :4], truth)
    result = []
    for index in predictions[:, 4].argsort(descending=True).tolist():
        overlap, target = overlaps[index].max(dim=0)
        if overlap >= MATCH_IOU:
            result.append((scores[index], 0, int(targets[target])))
            overlaps[:, target] = -1
        else:
            result.append((scores[index], 1, 0))
    return result


def operating_point(records, total, *, confidence=None, budget=None):
    """At a fixed threshold or under an FP cap, report misses and the actual FP count."""
    if (confidence is None) == (budget is None):
        raise ValueError("Supply exactly one of confidence or budget")
    if confidence is not None:
        selected = [(fp, hit) for score, fp, hit in records if score >= confidence]
        return {
            "confidence": confidence,
            "false_positive_candidates": sum(fp for fp, _ in selected),
            "missed": total - sum(hit for _, hit in selected),
        }
    best = {"confidence": 1.0, "false_positive_candidates": 0, "missed": total}
    misses, false_positives = total, 0
    ranked = sorted(records, key=lambda row: row[0], reverse=True)
    for score, tied in itertools.groupby(ranked, key=lambda row: row[0]):
        for _, false_positive, hit in tied:
            false_positives += false_positive
            misses -= hit
        if false_positives > budget:
            break
        if misses < best["missed"]:
            best = {"confidence": score, "false_positive_candidates": false_positives, "missed": misses}
    return best


class BudgetValidator(FireDiagnosticsValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.ranked = {"small_fire": [], "person": []}
        self.person_count = 0

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for index, pred in enumerate(preds):
            prepared = self._prepare_batch(index, batch)
            native = self._prepare_pred(pred, prepared).cpu()
            for class_id, key in ((0, "small_fire"), (1, "person")):
                truth = prepared["bbox"][prepared["cls"] == class_id].cpu()
                if class_id == 0:
                    sizes = truth[:, 2:] - truth[:, :2]
                    targets = sizes.prod(dim=1) < SMALL_AREA
                else:
                    self.person_count += len(truth)
                    targets = torch.ones(len(truth), dtype=torch.bool)
                self.ranked[key].extend(match_by_confidence(native[native[:, 5] == class_id], truth, targets))


def evaluate(weights, data, project, name, device):
    model = YOLO(str(weights))
    validators = []
    model.add_callback("on_val_end", validators.append)
    model.val(
        validator=BudgetValidator, data=data, split="val", imgsz=[480, 640], device=device,
        batch=1, workers=0, half=False, conf=EVAL_CONF, iou=EVAL_IOU, max_det=MAX_DET, rect=True,
        plots=False, project=str(project), name=name,
    )
    if len(validators) != 1:
        raise RuntimeError(f"Expected one validator for {name}, got {len(validators)}")
    validator = validators[0]
    if (validator.seen, validator.person_count, validator.small_count) != (1200, 633, 894):
        raise RuntimeError(f"Unexpected Protocol A VAL image or annotation counts for {name}")
    write_validation_results(validator)
    return validator


def comparison_row(validator, budgets):
    box = validator.metrics.box
    rows = {int(cls): i for i, cls in enumerate(box.ap_class_index)}
    result = {
        "mAP50-95": float(box.map),
        "fire_AP50-95": float(box.all_ap[rows[0]].mean()),
        "person_AP50-95": float(box.all_ap[rows[1]].mean()),
        "person_AP75": float(box.all_ap[rows[1], 5]),
        "inference_ms_per_image": float(validator.speed["inference"]),
        **validator.small_fire_ap.metrics(),
    }
    for key, total in (("small_fire", validator.small_count), ("person", validator.person_count)):
        result[key] = {
            "labels": total,
            "at_confidence_025": operating_point(validator.ranked[key], total, confidence=FIRE_CONF),
            "under_same_budget": operating_point(validator.ranked[key], total, budget=budgets[key]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = load_data(args.data, args.data_root.resolve(strict=True))
    if data.get("names") != {0: "fire", 1: "person"}:
        raise ValueError("Expected fire=0 and person=1")
    baseline = evaluate(args.baseline, data, args.project, "baseline", args.device)
    candidate = evaluate(args.candidate, data, args.project, "candidate", args.device)
    budgets = {
        key: operating_point(baseline.ranked[key], total, confidence=FIRE_CONF)["false_positive_candidates"]
        for key, total in (("small_fire", baseline.small_count), ("person", baseline.person_count))
    }
    report = {
        "split": "internal_val",
        "image_pairs": baseline.seen,
        "matching_iou": MATCH_IOU,
        "baseline_budget_confidence": FIRE_CONF,
        "fp_budgets": budgets,
        "baseline_checkpoint": str(args.baseline),
        "candidate_checkpoint": str(args.candidate),
        "baseline": comparison_row(baseline, budgets),
        "candidate": comparison_row(candidate, budgets),
    }
    result = args.project / "budget_comparison.json"
    write_json(result, report)
    print(f"同等误报预算对照：{result}", flush=True)


if __name__ == "__main__":
    main()
