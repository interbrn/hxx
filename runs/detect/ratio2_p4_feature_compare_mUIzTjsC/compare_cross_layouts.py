"""Match saved COCO predictions at common FP budgets and explain the 33-case replay."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median

from compare_ab_coco_predictions import group_by_image, to_xyxy
from evaluate_ab_cocoeval import write_json
from evaluate_cross_layouts import LAYOUTS, read_json
from run import associate, short_band, write_csv
from trace_resolution_chain_test import REFERENCE
from trace_ab import BASE

GROUPS = ("R1", "A", "A_P2cross", "B", "A_P4cross", "A_P5cross", "P2P4_cross")
CLASSES = ("fire", "person")
CHAIN = BASE / "resolution_chain_test_6xgr2gkz"


def working_point(events, budget):
    """Rank all saved predictions, allowing confidence below 0.25 where needed."""
    hits, fp, threshold = {}, 0, 1.0
    for cutoff, entries in groupby(sorted(events, key=lambda e: -e[0]), key=lambda e: e[0]):
        tied = list(entries)
        added_fp = sum(target is None for _, target, _ in tied)
        if fp + added_fp > budget:
            break
        hits.update({target: (score, overlap) for score, target, overlap in tied if target is not None})
        fp += added_fp
        threshold = cutoff
    return {"confidence": threshold, "fp": fp, "matched": len(hits)}, hits


def load_saved_predictions(evaluation):
    reference = REFERENCE / "official_test"
    paths = {"R1": CHAIN / "R1_predictions.json",
             "A": reference / "A_predictions.json", "B": reference / "B_predictions.json"}
    paths.update({name: evaluation / name / f"{name}_predictions.json" for name in LAYOUTS})
    metrics = {name: read_json(path.with_name(f"{name}_metrics.json"))["groups"]
               for name, path in paths.items()}
    truth = read_json(reference / "ground_truth.json")
    if len(truth["images"]) != 3366 or len(truth["annotations"]) != 5140:
        raise RuntimeError("Unexpected official TEST inventory")
    predictions = {}
    ids = {row["id"] for row in truth["images"]}
    for name, path in paths.items():
        rows = read_json(path)
        if any(row["image_id"] not in ids or row["category_id"] not in (1, 2) for row in rows):
            raise RuntimeError(f"Unexpected prediction ID/class in {path}")
        predictions[name] = group_by_image(rows)
    return truth, predictions, metrics


def match(truth, predictions, budgets):
    import torch

    torch.set_num_threads(2)
    events = {name: {category: [] for category in CLASSES} for name in GROUPS}
    annotations = group_by_image(truth["annotations"])
    targets = {}
    for image in truth["images"]:
        image_id = image["id"]
        gt = annotations[image_id]
        boxes = torch.tensor([to_xyxy(row["bbox"]) for row in gt], dtype=torch.float32).reshape(-1, 4)
        cls = torch.tensor([row["category_id"] - 1 for row in gt], dtype=torch.int64)
        for i, row in enumerate(gt):
            width, height = row["bbox"][2:]
            targets[image_id, i] = {
                "rgb": image["file_name"], "image_id": image_id, "target_index": i,
                "class": CLASSES[row["category_id"] - 1],
                "video": Path(image["file_name"]).stem.split("_frame_")[0],
                "area": width * height, "short_edge_px": min(width, height),
                "short_band": short_band(min(width, height)),
            }
        for name, by_image in predictions.items():
            detections = torch.tensor([(*to_xyxy(row["bbox"]), row["score"], row["category_id"] - 1)
                                       for row in by_image[image_id]], dtype=torch.float32).reshape(-1, 6)
            for category, score, index, overlap in associate(detections, boxes, cls, range(len(gt))):
                target = (image_id, index) if index is not None else None
                events[name][category].append((score, target, overlap))
    points, hits = {c: {} for c in CLASSES}, {c: {} for c in CLASSES}
    for category in CLASSES:
        for name in GROUPS:
            points[category][name], hits[category][name] = working_point(events[name][category], budgets[category])
            if points[category][name]["fp"] != budgets[category]:
                raise RuntimeError(f"{name}/{category} cannot match FP cap exactly with saved predictions")
    return targets, points, hits


def tally(keys, group, hits, parent):
    keys = set(keys)
    r1, base, cross = (set(hits[name]) & keys for name in ("R1", parent, group))
    lost_by_resolution = r1 - base
    return {"targets": len(keys), "hits": len(cross), "baseline_hits": len(base),
            "R1_hit_then_baseline_miss": len(lost_by_resolution),
            "recover_resolution_loss": len(lost_by_resolution & cross),
            "all_recovered_vs_baseline": len(cross - base),
            "new_losses_vs_baseline": len(base - cross),
            "net": len(cross) - len(base)}


def trace_cases(raw_dir, targets, points, hits):
    import numpy as np

    raw = read_json(raw_dir / "raw_manifest.json")
    fixed_cutoff = raw["threshold"]
    keys = {(row["rgb"], row["target_index"]): k for k, row in targets.items()}
    grid_boundaries = np.cumsum([height * width for height, width in raw["grid_shapes_hw"]])
    boxes = np.load(raw_dir / "raw_candidates.npz")
    cases = []
    for i, row in enumerate(raw["targets"]):
        key = keys[row["rgb"], int(row["target_index"])]
        if key not in hits["R1"] or key in hits["A"]:
            raise RuntimeError("Known case is no longer an R1 hit and baseline miss")
        base_score, base_iou = boxes["A_score"][i], boxes["A_iou"][i]
        base_qualified_score = float(base_score[base_iou >= .5].max())
        if base_qualified_score >= fixed_cutoff:
            raise RuntimeError("Known baseline low-score case did not reproduce")
        base_anchor = int(np.argmax(np.where(base_iou >= .5, base_score, -1)))
        for name in GROUPS[2:]:
            cut = points[name]["confidence"]
            matched_score, matched_iou = hits[name].get(key, (None, None))
            recovered = matched_score is not None
            scores, ious = boxes[f"{name}_score"][i], boxes[f"{name}_iou"][i]
            post = float(boxes[f"{name}_post_qualified_best"][i])
            qualified = ious >= .5
            anchor = int(np.argmax(np.where(qualified, scores, -1))) if qualified.any() else None
            qualified_score = float(scores[anchor]) if anchor is not None else None
            threshold_alone = bool(((base_iou >= .5) & (base_score >= cut)).any())
            score_only = bool(((base_iou >= .5) & (scores >= cut)).any())
            box_only = bool((qualified & (base_score >= cut)).any())
            if recovered:
                if qualified_score is None or qualified_score + .003 < cut or post + .003 < cut:
                    diagnosis = "cpu_gpu_replay_disagreement"
                elif threshold_alone:
                    diagnosis = "baseline_raw_already_passes_cross_cut"
                elif score_only and box_only:
                    diagnosis = "either_change_can_pass_raw_gate"
                elif score_only:
                    diagnosis = "score_change_sufficient"
                elif box_only:
                    diagnosis = "box_change_sufficient"
                else:
                    diagnosis = "score_and_box_change_needed"
            elif qualified_score is None:
                diagnosis = "no_qualified_raw_box"
            elif qualified_score + .003 < cut:
                diagnosis = "qualified_raw_box_low_score"
            elif post + .003 < cut:
                diagnosis = "lost_at_postprocess"
            elif post >= cut + .003:
                diagnosis = "kept_but_unmatched"
            else:
                diagnosis = "near_cutoff_or_cpu_gpu_difference"
            level = int(np.searchsorted(grid_boundaries, anchor, side="right")) if anchor is not None else None
            cell = anchor - (int(grid_boundaries[level-1]) if level else 0) if anchor is not None else None
            cases.append({
                **targets[key], "layout": name, "budget_threshold": cut, "recovered": recovered,
                "matched_score": matched_score, "matched_iou": matched_iou,
                "also_matched_at_original_common_threshold": recovered and matched_score >= fixed_cutoff,
                "A_best_raw_qualified_score": base_qualified_score, "A_best_qualified_anchor": base_anchor,
                "cross_best_raw_qualified_score": qualified_score, "cross_max_raw_iou": float(ious.max()),
                "cross_post_qualified_best": post if post >= 0 else None,
                "cross_at_A_anchor_score": float(scores[base_anchor]), "cross_at_A_anchor_iou": float(ious[base_anchor]),
                "cross_at_A_anchor_passes_score_and_iou": bool(scores[base_anchor] >= cut and ious[base_anchor] >= .5),
                "cross_best_anchor": anchor, "cross_best_head": "P"+str(2+level) if level is not None else None,
                "cross_best_cell_x": cell % raw["grid_shapes_hw"][level][1] if cell is not None else None,
                "cross_best_cell_y": cell // raw["grid_shapes_hw"][level][1] if cell is not None else None,
                "A_score_at_cross_anchor": float(base_score[anchor]) if anchor is not None else None,
                "A_iou_at_cross_anchor": float(base_iou[anchor]) if anchor is not None else None,
                "threshold_alone_passes_raw_gate": threshold_alone, "score_only_passes_raw_gate": score_only,
                "box_only_passes_raw_gate": box_only, "diagnosis": diagnosis,
            })
    boxes.close()
    post_replay = read_json(raw_dir / "nms_substitution.json")["records"]
    by_case = {(item["rgb"], item["target_index"], item["layout"]): item["matched"] for item in post_replay}
    if len(by_case) != len(cases):
        raise RuntimeError("NMS replay does not cover exactly the same cases")
    for row in cases:
        matches = by_case[row["rgb"], row["target_index"], row["layout"]]
        cut = row["budget_threshold"]
        passes = {variant: match is not None and match[0] >= cut for variant, match in matches.items()}
        for variant, match in matches.items():
            row[f"nms_{variant}_matched_score"] = match[0] if match else None
            row[f"nms_{variant}_passes"] = passes[variant]
        if not row["recovered"]:
            row["nms_diagnosis"] = "not_recovered"
        elif not passes["cross"]:
            row["nms_diagnosis"] = "cpu_gpu_replay_disagreement"
        elif passes["A"]:
            row["nms_diagnosis"] = "threshold_change_sufficient"
        elif passes["person_score_only"] and passes["box_only"]:
            row["nms_diagnosis"] = "either_change_sufficient"
        elif passes["person_score_only"]:
            row["nms_diagnosis"] = "person_score_change_sufficient"
        elif passes["box_only"]:
            row["nms_diagnosis"] = "box_change_sufficient"
        elif passes["person_score_and_box"]:
            row["nms_diagnosis"] = "person_score_and_box_both_needed"
        else:
            row["nms_diagnosis"] = "full_layout_output_needed"
    return cases


def run(evaluation, raw_dir):
    if read_json(evaluation / "manifest.json")["smoke_test"]:
        raise RuntimeError("Full comparison needs the complete TEST run")
    old = read_json(CHAIN / "chain_summary.json")["classes"]
    budgets = {key: old[key]["common_fp_budget"] for key in CLASSES}
    truth, predictions, metrics = load_saved_predictions(evaluation)
    targets, points, hits = match(truth, predictions, budgets)
    for category in CLASSES:
        for name in ("R1", "A", "B"):
            print(f"Old/new {category} {name}: {old[category]['working_points_all_sizes'][name]['matched']}"
                  f"/{points[category][name]['matched']} hits", flush=True)
    comparisons = {}
    for name, parent in [(name, "A") for name in GROUPS[2:]] + [("P2P4_cross", "A_P2cross")]:
        stats = {}
        for category in CLASSES:
            keys = [k for k, row in targets.items() if row["class"] == category]
            video2 = [k for k in keys if targets[k]["video"] == "video2"]
            small = [k for k in keys if targets[k]["area"] < 1024]
            stats[category] = {"all": tally(keys, name, hits[category], parent),
                               "video2": tally(video2, name, hits[category], parent),
                               "small_area": tally(small, name, hits[category], parent)}
        comparisons[f"{parent}->{name}"] = stats
    records = []
    for key, row in targets.items():
        cohort = hits[row["class"]]
        for name in GROUPS[2:]:
            matched_score, matched_iou = cohort[name].get(key, (None, None))
            records.append({**row, "layout": name, "R1_hit": key in cohort["R1"], "A_hit": key in cohort["A"],
                            "layout_hit": matched_score is not None, "layout_score": matched_score,
                            "layout_iou": matched_iou})
    cases = trace_cases(raw_dir, targets, points["person"], hits["person"])
    summary = {}
    for name in GROUPS[2:]:
        subset = [row for row in cases if row["layout"] == name]
        recovered = [row for row in subset if row["recovered"]]
        paired = [row["cross_best_raw_qualified_score"]-row["A_best_raw_qualified_score"]
                  for row in subset if row["cross_best_raw_qualified_score"] is not None]
        summary[name] = {
            "targets": len(subset), "recovered": len(recovered),
            "video2_recovered": sum(row["video"] == "video2" for row in recovered),
            "recovered_at_budget_and_original_threshold": sum(row["also_matched_at_original_common_threshold"] for row in recovered),
            "median_raw_best_qualified_score_change": median(paired) if paired else None,
            "recovered_also_pass_at_A_best_anchor": sum(row["cross_at_A_anchor_passes_score_and_iou"] for row in recovered),
            "recovery_diagnosis": dict(Counter(row["diagnosis"] for row in recovered)),
            "recovery_after_nms": dict(Counter(row["nms_diagnosis"] for row in recovered)),
            "not_recovered_but_raw_box_above_cut": sum(
                not row["recovered"] and row["cross_best_raw_qualified_score"] is not None
                and row["cross_best_raw_qualified_score"] > row["budget_threshold"] + .003 for row in subset),
            "still_missed_diagnosis": dict(Counter(row["diagnosis"] for row in subset if not row["recovered"])),
        }
    write_csv(evaluation / "per_target_layouts.csv", records)
    write_csv(evaluation / "low_score_33_layouts.csv", cases)
    result = {"evaluator": "COCOeval", "matching_iou": .5, "images": len(truth["images"]),
              "budget": budgets, "coco": metrics, "working_points": points,
              "layout_comparisons": comparisons, "low_score_33": summary,
              "raw_replay": str(raw_dir), "raw_counterfactual_scope": "Decoded anchor-aligned raw score/IoU gate only",
              "note": "Match by descending score one-to-one by category. FP thresholds selected on TEST for diagnosis."}
    write_json(evaluation / "layout_diagnosis.json", result)
    print(f"Diagnosis complete: {evaluation / 'layout_diagnosis.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("raw_replay", type=Path)
    args = parser.parse_args()
    run(args.evaluation, args.raw_replay)
