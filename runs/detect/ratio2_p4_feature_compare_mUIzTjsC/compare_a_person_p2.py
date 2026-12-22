"""Compare real A with archived R1 features on the 33 same-threshold low-score people."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from probe_fixed_r1_person_features import (
    balanced_accuracy, fit_probe, predict_probe, region_weights, write_csv, write_json,
)
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, IMAGE_SIZE, associate, load_archives, trace_boxes
from trace_resolution_chain_test import REFERENCE, R1
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

R1_FEATURES = BASE / "fixed_r1_person_features_j9o7zaxv"
CHAIN = BASE / "resolution_chain_test_6xgr2gkz"
RAW = BASE / "resolution_loss_raw_vns7um4o/changed_targets_raw.csv"
LAYERS = ("IR_P2", "IR_P2_ALIGNED", "FUSED_P2")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return row["rgb"], int(row["target_index"])


def identify_targets():
    """Reproduce membership using saved post-NMS predictions at one common threshold."""
    import torch
    from compare_ab_coco_predictions import group_by_image, to_xyxy

    truth = json.loads((REFERENCE / "official_test/ground_truth.json").read_text())
    annotations = group_by_image(truth["annotations"])
    predictions = {
        "R1": group_by_image(json.loads((CHAIN / "R1_predictions.json").read_text())),
        "A": group_by_image(json.loads((REFERENCE / "official_test/A_predictions.json").read_text())),
    }
    cutoff = json.loads((CHAIN / "chain_summary.json").read_text())[
        "classes"]["person"]["working_points_all_sizes"]["R1"]["confidence"]
    hits = {"R1": set(), "A": set()}
    people = set()
    for image in truth["images"]:
        image_id, rgb = image["id"], image["file_name"]
        gt = annotations[image_id]
        boxes = torch.tensor([to_xyxy(row["bbox"]) for row in gt], dtype=torch.float32).reshape(-1, 4)
        classes = torch.tensor([row["category_id"] - 1 for row in gt])
        people.update((rgb, index) for index, row in enumerate(gt) if row["category_id"] == 2)
        for name in hits:
            after = torch.tensor([
                (*to_xyxy(row["bbox"]), row["score"], row["category_id"] - 1)
                for row in predictions[name][image_id]
            ], dtype=torch.float32).reshape(-1, 6)
            hits[name].update((rgb, index) for label, score, index, _ in
                              associate(after, boxes, classes, range(len(gt)))
                              if label == "person" and index is not None and score >= cutoff)
    raw = {key(row): row for row in read_csv(RAW) if row["class"] == "person"}
    lost = hits["R1"] - hits["A"]
    low = {item for item in lost if raw[item]["A_raw_qualified_score"]
           and float(raw[item]["A_raw_qualified_score"]) < cutoff}
    if (len(people), len(lost), len(low), len(hits["A"] - hits["R1"])) != (1739, 42, 33, 21):
        raise RuntimeError("The archived common-threshold cohort was not reproduced")
    selected = [raw[item] for item in sorted(low)]
    if Counter(row["video"] for row in selected)["video2"] != 24:
        raise RuntimeError("Expected 24 video2 people")
    reduced = {key(row): row for row in read_csv(R1_FEATURES / "person_score_changes.csv")}
    if sum(reduced[item]["reduced_detected"] == "True" for item in low) != 28:
        raise RuntimeError("The fixed-R1 reduced-input comparison changed")
    return selected, hits, cutoff


def spatial_metrics(fmap, boxes, truth):
    """Use each native grid's cells and the archived RGB-coordinate ROI definition."""
    import torch
    height, width = fmap.shape[-2:]
    device = fmap.device
    foreground = region_weights(boxes, height, width, device)
    blocked = region_weights(truth, height, width, device).amax(dim=0)
    context = []
    for x1, y1, x2, y2 in boxes:
        padx, pady = max(8, (x2 - x1) * .5), max(8, (y2 - y1) * .5)
        context.append([max(0, x1 - padx), max(0, y1 - pady),
                        min(640, x2 + padx), min(480, y2 + pady)])
    outer = region_weights(context, height, width, device)
    background_weights = (outer - blocked).clamp_min(0)
    background_area = background_weights.sum(dim=(1, 2))
    rms = fmap.float().square().mean(dim=0).sqrt()
    target = (rms * foreground).sum(dim=(1, 2)) / foreground.sum(dim=(1, 2)).clamp_min(1e-8)
    background = (rms * background_weights).sum(dim=(1, 2)) / background_area.clamp_min(1e-8)
    contrast = (target - background) / (target + background).clamp_min(1e-8)
    centers = torch.tensor([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes], device=device)
    diagonal = torch.tensor([((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** .5 for b in boxes], device=device)
    gy = (torch.arange(height, device=device, dtype=torch.float32) + .5) * 480 / height
    gx = (torch.arange(width, device=device, dtype=torch.float32) + .5) * 640 / width
    distance2 = ((gx[None, None, :] - centers[:, 0, None, None]) ** 2
                 + (gy[None, :, None] - centers[:, 1, None, None]) ** 2)
    excess = (rms[None] - background[:, None, None]).clamp_min(0) * outer
    energy = excess.sum(dim=(1, 2))
    radius = ((excess * distance2).sum(dim=(1, 2)) / energy.clamp_min(1e-8)).sqrt() / diagonal.clamp_min(1e-8)
    return [
        {"contrast": float(contrast[i]) if background_area[i] > 0 else None,
         "radius": float(radius[i]) if background_area[i] > 0 and energy[i] > 0 else None}
        for i in range(len(boxes))
    ]


def capture_p2(model, hooks):
    captured = {}

    def native(_module, _inputs, output):
        captured["IR_P2"] = output

    def aligned(_module, inputs):
        captured["IR_P2_ALIGNED"] = inputs[1]

    def fused(_module, _inputs, output):
        captured["FUSED_P2"] = output

    hooks.enter_context(model.backbone_ir[model.FUSION_LAYER_INDICES["p2"]].register_forward_hook(native))
    hooks.enter_context(model.fusion_convs["p2"].register_forward_pre_hook(aligned))
    hooks.enter_context(model.fusion_convs["p2"].register_forward_hook(fused))
    return captured


def compare_spatial(rows, selected):
    previous = {(row["rgb"], int(row["target_index"]), row["layer"]): row
                for row in read_csv(R1_FEATURES / "person_spatial_changes.csv")}
    selected_keys = {key(row) for row in selected}
    joined = []
    for row in rows:
        reference_layer = "IR_P2" if row["layer"] == "IR_P2_ALIGNED" else row["layer"]
        old = previous[(row["rgb"], row["target_index"], reference_layer)]
        entry = {**row, "selected_low_score_33": key(row) in selected_keys}
        for condition in ("native", "reduced"):
            for field, old_field in (("contrast", "target_background_contrast"),
                                     ("radius", "normalized_response_radius")):
                value = old[condition + "_" + old_field]
                entry["R1_" + condition + "_" + field] = float(value) if value else None
        joined.append(entry)
    return joined


def summarize_spatial(rows):
    report = {}
    for layer in LAYERS:
        report[layer] = {}
        strata = {
            "all_extracted_people": [r for r in rows if r["layer"] == layer],
            "low_score_33": [r for r in rows if r["layer"] == layer and r["selected_low_score_33"]],
            "low_score_video2": [r for r in rows if r["layer"] == layer and r["selected_low_score_33"] and r["video"] == "video2"],
            "low_score_other_videos": [r for r in rows if r["layer"] == layer and r["selected_low_score_33"] and r["video"] != "video2"],
        }
        for cohort, group in strata.items():
            changes = {"targets": len(group)}
            for condition in ("native", "reduced"):
                for field in ("contrast", "radius"):
                    pairs = [(r["A_" + field], r["R1_" + condition + "_" + field])
                             for r in group if r["A_" + field] is not None and r["R1_" + condition + "_" + field] is not None]
                    delta = [a - r1 for a, r1 in pairs]
                    changes[condition + "_" + field] = {
                        "pairs": len(delta),
                        "A_median": median(a for a, _ in pairs) if pairs else None,
                        "R1_median": median(r1 for _, r1 in pairs) if pairs else None,
                        "median_A_minus_R1": median(delta) if delta else None,
                        "A_lower": sum(d < 0 for d in delta), "A_higher": sum(d > 0 for d in delta),
                    }
            report[layer][cohort] = changes
    return report


def run_probes(output, embeddings, metadata, selected, check):
    """Fit a separate readout for each model. Cross-condition evaluation only within R1."""
    import numpy as np

    selected_keys = {key(row) for row in selected}
    test_rows = metadata["test"]
    labels = embeddings["test"]["labels"]
    masks = {
        "low_score_33": np.array([key(row) in selected_keys for row in test_rows]),
        "low_score_video2": np.array([key(row) in selected_keys and Path(row["rgb"]).stem.startswith("video2_frame_") for row in test_rows]),
        "low_score_other_videos": np.array([key(row) in selected_keys and not Path(row["rgb"]).stem.startswith("video2_frame_") for row in test_rows]),
    }
    reference = {}
    for split in ("train", "val", "test"):
        reference[split] = {}
        archived_rows = read_csv(R1_FEATURES / split / "region_metadata.csv")
        positions = {(row["rgb"], row["target_index"], row["class"], row["x1"], row["y1"], row["x2"], row["y2"]): i
                     for i, row in enumerate(archived_rows)}
        indices = [positions[(row["rgb"], row["target_index"], row["class"], row["x1"], row["y1"], row["x2"], row["y2"])]
                   for row in metadata[split]]
        for condition in ("native", "reduced"):
            with np.load(R1_FEATURES / split / (condition + "_person_background_features.npz")) as archive:
                reference[split][condition] = {layer: archive[layer][indices] for layer in ("IR_P2", "FUSED_P2")}
                if not np.array_equal(archive["labels"][indices], embeddings[split]["labels"]):
                    raise RuntimeError("Reference labels or ROI order changed")

    report, predictions = {}, []
    for layer in LAYERS:
        conditions = ("A",) if layer == "IR_P2_ALIGNED" else ("R1_native", "R1_reduced", "A")
        report[layer] = {}
        for training_condition in conditions:
            def features(split, condition):
                if condition == "A":
                    return embeddings[split][layer]
                return reference[split][condition.removeprefix("R1_")][layer]
            choices = []
            for alpha in (.001, .01, .1, 1.0):
                probe = fit_probe(features("train", training_condition), embeddings["train"]["labels"], alpha)
                metric = balanced_accuracy(embeddings["val"]["labels"],
                                           predict_probe(probe, features("val", training_condition)))
                choices.append((metric["balanced_accuracy"], alpha, probe))
            best, alpha, probe = max(choices, key=lambda item: item[0])
            result = {"selected_alpha": alpha, "validation_balanced_accuracy": best}
            evaluation_conditions = ("A",) if training_condition == "A" else ("R1_native", "R1_reduced")
            for condition in evaluation_conditions:
                scores = predict_probe(probe, features("test", condition))
                metric = balanced_accuracy(labels, scores)
                metric["selected_cohorts"] = {}
                decisions = scores.argmax(axis=1)
                for cohort, mask in masks.items():
                    metric["selected_cohorts"][cohort] = {
                        "targets": int(mask.sum()), "recognized": int((decisions[mask] == 1).sum()),
                    }
                result[condition] = metric
                for i in np.flatnonzero(masks["low_score_33"]):
                    predictions.append({"rgb": test_rows[i]["rgb"], "target_index": test_rows[i]["target_index"],
                                        "layer": layer, "trained_on": training_condition, "tested_on": condition,
                                        "person_prediction": int(decisions[i]),
                                        "person_minus_background_readout": float(scores[i, 1] - scores[i, 0])})
            report[layer][training_condition + "_trained"] = result
    write_json(output / "category_probe.json", {"smoke_test": check, "layers": report,
               "task": "GT-region personnel versus annotation-excluding sampled background; independent detector readouts"})
    write_csv(output / "selected_person_probe_predictions.csv", predictions)
    return report


def run(output, uuid, check, targets_only):
    import numpy as np
    import torch
    from ultralytics.utils.metrics import box_iou
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    selected, hits, cutoff = identify_targets()
    selected_keys = {key(row) for row in selected}
    source_summary = json.loads((R1_FEATURES / "summary.json").read_text())
    if source_summary["smoke_test"] or sha256(R1) != source_summary["weights_sha256"]:
        raise RuntimeError("Expected the completed audited R1 feature archive")
    archive = load_archives()["A"]
    reference_manifest = json.loads((REFERENCE / "manifest.json").read_text())
    weight_hash = archive.manifest()["weights_sha256"]
    if weight_hash != reference_manifest["weights"]["A"]["weights_sha256"]:
        raise RuntimeError("A checkpoint changed")
    splits = {name: Path(archive.data[name]) for name in ("train", "val")}
    splits["test"] = Path(reference_manifest["splits"]["official_test"]["path"])
    for name, path in splits.items():
        if sha256(path) != source_summary["split_sha256"][name]:
            raise RuntimeError(f"{name} split differs from the R1 feature archive")
    write_csv(output / "selected_low_score_33.csv", selected)
    model = archive.model(device).eval()
    if model.resolution_ratio != 2 or model.fusion_type != "concat":
        raise RuntimeError("Expected the archived A same-layer 2:1 detector")
    spatial, score_rows, metadata, embeddings, shapes = [], [], {}, {}, {}
    with ExitStack() as hooks, torch.inference_mode():
        captured = capture_p2(model, hooks)
        for split, path in splits.items():
            if targets_only and split != "test":
                continue
            rows = read_csv(R1_FEATURES / split / "region_metadata.csv")
            by_frame = defaultdict(list)
            for row in rows:
                by_frame[row["rgb"]].append(row)
            frames = {row["rgb"] for row in selected} if targets_only else None
            if check:
                if split == "test":
                    frames = {next(row["rgb"] for row in selected if row["video"] == video)
                              for video in ("video2", "video3")}
                else:
                    frames = {next(rgb for rgb, entries in by_frame.items()
                                   if {r["class"] for r in entries} == {"person", "sampled_background"})}
            folder = output / split
            folder.mkdir()
            validator, loader = validation_subset(replace(archive, data={
                **archive.data, "resolution_ratio": 2, "ir_size": [240, 320], "val": str(path),
            }), frames, device, folder)
            vectors = {layer: [] for layer in LAYERS}
            ordered_rows = []
            for step, batch in enumerate(loader, 1):
                batch = validator.preprocess(batch)
                prepared = validator._prepare_batch(0, batch)
                if tuple(prepared["ori_shape"]) != IMAGE_SIZE or tuple(prepared["imgsz"]) != IMAGE_SIZE:
                    raise RuntimeError("Unexpected RGB-coordinate geometry")
                rgb = batch["im_file"][0]
                entries = by_frame.get(rgb, [])
                if not entries:
                    continue
                truth, classes = prepared["bbox"].cpu(), prepared["cls"].cpu()
                people = [row for row in entries if row["class"] == "person"]
                if {int(row["target_index"]) for row in people} != set((classes == 1).nonzero(as_tuple=True)[0].tolist()):
                    raise RuntimeError("Personnel annotations differ from archived ROI membership")
                for row in people:
                    i = int(row["target_index"])
                    expected = torch.tensor([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
                    if (truth[i] - expected).abs().max() > .002:
                        raise RuntimeError("Archived RGB target region changed")
                regions = [[float(row[k]) for k in ("x1", "y1", "x2", "y2")] for row in entries]
                captured.clear()
                raw = trace_boxes(model(batch["img"]), prepared, validator, class_id=None)
                expected_shapes = {"IR_P2": (60, 80), "IR_P2_ALIGNED": (120, 160), "FUSED_P2": (120, 160)}
                for layer in LAYERS:
                    fmap = captured[layer][0].float()
                    if tuple(fmap.shape[-2:]) != expected_shapes[layer]:
                        raise RuntimeError(f"Unexpected A grid for {layer}: {fmap.shape}")
                    shapes[layer] = list(fmap.shape)
                    weights = region_weights(regions, *fmap.shape[-2:], device)
                    normalized = weights / weights.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
                    vectors[layer].append(torch.einsum("nhw,chw->nc", normalized, fmap).cpu().numpy())
                ordered_rows.extend(entries)
                if split == "test" and people:
                    matches = {i for label, score, i, _ in associate(raw[2], truth, classes, range(len(truth)))
                               if label == "person" and i is not None and score >= cutoff}
                    for row in people:
                        i = int(row["target_index"])
                        if (i in matches) != ((rgb, i) in hits["A"]):
                            raise RuntimeError("A common-threshold replay disagrees with saved predictions")
                        if (rgb, i) in selected_keys:
                            overlap = box_iou(raw[0], truth[i:i + 1]).flatten()
                            qualified = overlap >= .5
                            if not qualified.any():
                                raise RuntimeError("A selected low-score target lost all qualified raw boxes")
                            anchor = int(raw[1][1].masked_fill(~qualified, -1).argmax())
                            saved = next(r for r in selected if key(r) == (rgb, i))
                            score = float(raw[1][1, anchor])
                            if abs(score - float(saved["A_raw_qualified_score"])) > .003 or score >= cutoff:
                                raise RuntimeError("A raw score failed to reproduce the archived low-score diagnosis")
                            score_rows.append({
                                "rgb": rgb, "target_index": i, "video": saved["video"],
                                "short_edge_px": float(saved["short_edge_px"]),
                                "R1_archived_best_qualified_person_score": float(saved["R1_raw_qualified_score"]),
                                "A_archived_best_qualified_person_score": float(saved["A_raw_qualified_score"]),
                                "A_replayed_best_qualified_person_score": score,
                                "A_iou_at_best_qualified_score": float(overlap[anchor]),
                                "A_fire_score_at_same_candidate": float(raw[1][0, anchor]),
                                "A_best_qualified_prediction_index": anchor,
                            })
                    boxes = [[float(row[k]) for k in ("x1", "y1", "x2", "y2")] for row in people]
                    for layer in LAYERS:
                        measurements = spatial_metrics(captured[layer][0], boxes, truth.tolist())
                        for row, values in zip(people, measurements, strict=True):
                            spatial.append({
                                "rgb": rgb, "target_index": int(row["target_index"]),
                                "video": Path(rgb).stem.split("_frame_")[0], "layer": layer,
                                "A_contrast": values["contrast"], "A_radius": values["radius"],
                            })
                if step % 250 == 0 or step == len(loader.dataset):
                    print(f"A {split}: {step}/{len(loader.dataset)} pairs", flush=True)
            metadata[split] = ordered_rows
            embeddings[split] = {layer: np.concatenate(vectors[layer]) for layer in LAYERS}
            embeddings[split]["labels"] = np.array([int(row["class"] == "person") for row in ordered_rows])
            write_csv(folder / "region_metadata.csv", ordered_rows)
            np.savez_compressed(folder / "A_person_background_features.npz", **embeddings[split])
            if frames is None and ordered_rows != rows:
                raise RuntimeError("Full A extraction did not reproduce the exact R1 region order")
    joined = compare_spatial(spatial, selected)
    write_csv(output / "person_spatial_comparison.csv", joined)
    write_csv(output / "selected_person_score_replay.csv", score_rows)
    if not check and len(score_rows) != 33:
        raise RuntimeError("Incomplete selected-target replay")
    summary = {
        "smoke_test": check, "targets_only": targets_only, "person_threshold": cutoff,
        "selected_targets": len(score_rows), "selected_video_counts": dict(Counter(r["video"] for r in score_rows)),
        "A_feature_shapes_CHW": shapes, "spatial": summarize_spatial(joined),
        "weights_sha256": {"R1": sha256(R1), "A": weight_hash},
        "split_sha256": {name: sha256(path) for name, path in splits.items()},
        "reference_region_sha256": {name: sha256(R1_FEATURES / name / "region_metadata.csv") for name in splits},
        "source_script_sha256": sha256(Path(__file__)),
        "gpu_uuid": uuid, "reference_features": str(R1_FEATURES),
        "interpretation": "Independent R1/A checkpoints; spatial response and GT-region probe results are descriptive. FUSED_P2 is post-concat projection. A IR_P2 is native; IR_P2_ALIGNED is the actual bilinear fusion input. R1 P2 is already on the fusion grid.",
    }
    if not targets_only:
        summary["probes"] = run_probes(output, embeddings, metadata, selected, check)
    write_json(output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("smoke_test", "targets_only", "selected_targets", "selected_video_counts")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4), help="Physical GPU index")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true", help="Bounded CPU loader, replay and probe check")
    parser.add_argument("--targets-only", action="store_true", help="Only replay frames containing the 33 targets; category probes require the full run")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and (args.gpu is not None or args.targets_only):
        parser.error("--check uses CPU and checks all split/probe stages")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="a_person_p2_check_") as folder:
            run(Path(folder), None, True, False)
        print("CPU check passed.", flush=True)
        return
    prefix = "a_person_p2_targets_" if args.targets_only else "a_person_p2_features_"
    output = Path(mkdtemp(prefix=prefix, dir=BASE))
    print(f"Output directory: {output}", flush=True)
    run(output, uuid, False, args.targets_only)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
