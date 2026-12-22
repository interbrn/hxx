"""Combine all 16 layouts and compare them at common held-out false-positive counts."""
import argparse
from itertools import combinations
from pathlib import Path

import compare_cross_layouts as comparison
from evaluate_ab_cocoeval import write_json
from evaluate_multi_cross_layouts import MISSING, PRIOR
from evaluate_cross_layouts import LAYOUTS, read_json
from run import write_csv

STAGES = ("p2","p3","p4","p5")
ROUTES = {"A":(), "B":("p3",), **{name: spec[0] for name,spec in {**LAYOUTS, **MISSING}.items()}}


def read_results(primary, secondary, tertiary, fourth):
    source_dir = comparison.REFERENCE / "official_test"
    sources = {"R1": comparison.CHAIN / "R1_predictions.json",
               "A": source_dir / "A_predictions.json", "B": source_dir / "B_predictions.json"}
    sources.update({name: PRIOR / name / f"{name}_predictions.json" for name in LAYOUTS})
    partitions = {
        primary: ("P2P5_cross","B_P2cross","K"),
        secondary: ("L","J_P3same","K_P2cross"),
        tertiary: ("L_P2cross","P2P4P5_cross","J"),
        fourth: ("J_P2cross",),
    }
    gt = read_json(source_dir / "ground_truth.json")
    prior_manifest = read_json(PRIOR / "manifest.json")
    for root,names in partitions.items():
        manifest = read_json(root / "manifest.json")
        if manifest["smoke_test"] or not all(
            manifest[key] == prior_manifest[key] for key in ("test_sha256","nms","coco_max_det","evaluator")
        ):
            raise RuntimeError(f"Incompatible evaluation manifest: {root}")
        if read_json(root / "ground_truth.json") != gt:
            raise RuntimeError(f"COCO ground truth differs: {root}")
        for name in names:
            if name not in manifest["groups"]:
                raise RuntimeError(f"{name} is absent from the evaluated groups at {root}")
            sources[name] = root / name / f"{name}_predictions.json"
    gt_ids = {image["id"] for image in gt["images"]}
    predictions, metrics = {}, {}
    for name,path in sources.items():
        preds = read_json(path)
        if any(row["image_id"] not in gt_ids or row["category_id"] not in (1,2) for row in preds):
            raise RuntimeError(f"Unexpected image/category IDs in {path}")
        metric = read_json(path.with_name(f"{name}_metrics.json"))
        if metric["images"] != len(gt_ids) or metric["predictions"] != len(preds):
            raise RuntimeError(f"{name}: inconsistent saved predictions or metric inventory")
        metrics[name] = metric["groups"]
        predictions[name] = comparison.group_by_image(preds)
    batched = read_json(primary / "A/A_metrics.json")
    if batched["images"] != len(gt_ids):
        raise RuntimeError("Full-image A reproducibility check is incomplete")
    metrics_delta = {kind:{field:100*(value-metrics["A"][kind][field]) for field,value in row.items()}
                     for kind,row in batched["groups"].items()}
    predictions["A_batch8"] = comparison.group_by_image(read_json(primary / "A/A_predictions.json"))
    return gt, predictions, metrics, metrics_delta, {name:str(path) for name,path in sources.items()}


def run(current, primary, secondary, tertiary, fourth):
    by_route = {stages: name for name,stages in ROUTES.items()}
    expected = {subset for count in range(5) for subset in combinations(STAGES, count)}
    if set(by_route) != expected or len(ROUTES) != 16:
        raise RuntimeError("Expected one layout per subset of P2-P5")
    truth, predictions, metrics, a_batch_delta, sources = read_results(primary, secondary, tertiary, fourth)
    budgets = {"fire":413, "person":270}
    comparison.GROUPS = tuple(predictions)
    targets, points, hits = comparison.match(truth, predictions, budgets)
    a_counts = {label:points[label]["A_batch8"]["matched"]-points[label]["A"]["matched"] for label in budgets}
    a_members = {label:len(set(hits[label]["A"]) ^ set(hits[label]["A_batch8"])) for label in budgets}
    # A deliberately large discrepancy would require investigation before pooling routine batches.
    if max(abs(v) for row in a_batch_delta.values() for v in row.values()) > .10 or max(abs(v) for v in a_counts.values()) > 3:
        raise RuntimeError(f"Batched A differs from batch1: {a_batch_delta}, {a_counts}")
    by_class = {label:[key for key,row in targets.items() if row["class"] == label] for label in budgets}
    small_fire = [key for key in by_class["fire"] if targets[key]["area"] <1024]
    import csv
    with (PRIOR / "low_score_33_layouts.csv").open(encoding="utf-8-sig") as stream:
        case_rows = [row for row in csv.DictReader(stream) if row["layout"] == "A_P2cross"]
    case_ids = {(int(row["image_id"]),int(row["target_index"])) for row in case_rows}
    if len(case_ids) != 33 or any(key in hits["person"]["A"] for key in case_ids):
        raise RuntimeError("The low-score target subset does not match the previous run")
    case_video2 = {key for key in case_ids if targets[key]["video"]=="video2"}

    rows, contrasts, cases = [], [], []
    for stages,name in sorted(by_route.items(), key=lambda item:(len(item[0]),item[0])):
        label = "+".join(stages).upper() or "same-layer"
        row = {"layout": label,"group":name,"cross_count":len(stages),
               "overall_AP50_95":100*metrics[name]["overall"]["AP50-95"],
               "overall_AP75":100*metrics[name]["overall"]["AP75"],
               "fire_AP50_95":100*metrics[name]["fire"]["AP50-95"],
               "person_AP50_95":100*metrics[name]["person"]["AP50-95"],
               "small_fire_AP50_95":100*metrics[name]["small_fire"]["AP50-95"]}
        row["overall_AP50_95_delta_pp_vs_A"] = row["overall_AP50_95"]-100*metrics["A"]["overall"]["AP50-95"]
        for category,keys in by_class.items():
            row.update({f"{category}_{key}":value for key,value in
                        comparison.tally(keys,name,hits[category],"A").items()})
            row[f"{category}_threshold"] = points[category][name]["confidence"]
        row.update({f"small_fire_{key}":value for key,value in
                    comparison.tally(small_fire,name,hits["fire"],"A").items()})
        row["recovered_among_33"] = len(case_ids & set(hits["person"][name]))
        row["recovered_among_24_video2"] = len(case_video2 & set(hits["person"][name]))
        for key in sorted(case_ids):
            score,iou = hits["person"][name].get(key,(None,None))
            cases.append({**targets[key],"layout":label,"group":name,"hit":score is not None,
                          "matched_score":score,"matched_iou":iou,"threshold":row["person_threshold"]})
        rows.append(row)

        for stage in stages:
            parent_stages = tuple(s for s in stages if s != stage)
            parent = by_route[parent_stages]
            edge = {"parent": "+".join(parent_stages).upper() or "same-layer", "layout":label,
                    "added_stage":stage.upper()}
            for kind in ("overall","person","fire","small_fire"):
                edge[kind+"_AP50_95_delta_pp"] = 100*(metrics[name][kind]["AP50-95"]-metrics[parent][kind]["AP50-95"])
            for category,keys in by_class.items():
                change = comparison.tally(keys,name,hits[category],parent)
                edge.update({f"{category}_{key}":change[key] for key in
                             ("all_recovered_vs_baseline","new_losses_vs_baseline","net")})
            contrasts.append(edge)
    if len(rows)!=16 or len(contrasts)!=32 or len(cases)!=528:
        raise RuntimeError("Incomplete subset contrasts")
    write_csv(current/"layouts_all_16.csv",rows)
    write_csv(current/"add_one_stage_32.csv",contrasts)
    write_csv(current/"low_score_33_all_layouts.csv",cases)
    write_json(current/"layout_summary.json",{
        "images":len(truth["images"]),"budgets":budgets,"reference_R1":metrics["R1"],
        "A_batch8_minus_batch1_AP_pp":a_batch_delta,
        "A_batch8_minus_batch1_matched_counts":a_counts,
        "A_batch8_vs_batch1_target_membership_changes":a_members,
        "layouts":rows,"add_one_stage":contrasts,"source_predictions":sources,
        "notes":["Equal-FP thresholds are selected on TEST for analysis",
                 "Batch size 8 on the ten new multi-stage layouts, verified with a batch-size-eight repeat of A"],
    })
    print(f"Complete: {current / 'layout_summary.json'}",flush=True)


if __name__ == "__main__":
    from tools.ratio2_complement_runtime import configure_cuda_visibility
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("primary",type=Path)
    parser.add_argument("secondary",type=Path)
    parser.add_argument("tertiary",type=Path)
    parser.add_argument("fourth",type=Path)
    args = parser.parse_args()
    configure_cuda_visibility(None,False,cpu=True)
    args.output.mkdir(exist_ok=True)
    run(args.output, args.primary, args.secondary, args.tertiary, args.fourth)
