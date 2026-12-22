"""Trace fixed P2 prediction positions through fusion, neck and personnel classification."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory, mkdtemp

from compare_a_person_p2 import (
    R1_FEATURES, REFERENCE, R1, identify_targets, key, read_csv,
)
from probe_fixed_r1_person_features import (
    balanced_accuracy, fit_probe, predict_probe, write_csv, write_json,
)
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, IMAGE_SIZE, load_archives, trace_boxes
from tools.ratio2_complement_runtime import configure_cuda_visibility, check_cuda_visibility

STAGES = ("FUSED_P2", "NECK_P2", "CLS_BLOCK1", "CLS_BLOCK2")
MODELS = ("R1", "A")
GRID_HEIGHT, GRID_WIDTH = 120, 160
P2_ANCHORS = GRID_HEIGHT * GRID_WIDTH


def capture_stages(model, stack):
    captured = {}

    def save(name):
        def hook(_module, _inputs, output):
            captured[name] = output.detach()
        return hook

    def neck(_module, inputs):
        captured["NECK_P2"] = inputs[0].detach()

    branch = model.head[-1].cv3[0]
    if len(branch) != 3 or tuple(branch[-1].kernel_size) != (1, 1):
        raise RuntimeError("Expected two classification blocks and a 1x1 personnel readout")
    stack.enter_context(model.fusion_convs["p2"].register_forward_hook(save("FUSED_P2")))
    stack.enter_context(branch.register_forward_pre_hook(neck))
    for index, name in enumerate(("CLS_BLOCK1", "CLS_BLOCK2", "LOGITS")):
        stack.enter_context(branch[index].register_forward_hook(save(name)))
    return captured


def decoded_tensor(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def verify_capture(captured, output, readout):
    import torch
    decoded = decoded_tensor(output)
    for stage in (*STAGES, "LOGITS"):
        if tuple(captured[stage].shape[-2:]) != (GRID_HEIGHT, GRID_WIDTH):
            raise RuntimeError(f"Unexpected P2 grid at {stage}")
    score = captured["LOGITS"][:, 1].flatten(1).sigmoid()
    if not torch.allclose(score, decoded[:, 5, :P2_ANCHORS], atol=1e-6, rtol=1e-5):
        raise RuntimeError("P2 raw prediction ordering differs from classifier logits")
    # Match the production convolution shape and backend precision, including CUDA TF32.
    # A standalone einsum can use different arithmetic from the convolution.
    reconstructed = torch.nn.functional.conv2d(
        captured["CLS_BLOCK2"], readout.weight, readout.bias,
        stride=readout.stride, padding=readout.padding,
        dilation=readout.dilation, groups=readout.groups,
    )
    if not torch.allclose(reconstructed, captured["LOGITS"], atol=2e-5, rtol=1e-5):
        error = float((reconstructed - captured["LOGITS"]).abs().max())
        raise RuntimeError(f"Personnel logit reconstruction failed: max_abs_error={error:.8g}")


def center_indices(rows, truth):
    """Sample nearest stride-4 cell to each archived ROI center, identically for both models."""
    import numpy as np
    boxes = np.array([[float(row[k]) for k in ("x1", "y1", "x2", "y2")] for row in rows])
    centers = (boxes[:, :2] + boxes[:, 2:]) * .5
    x = np.floor(centers[:, 0] / 4).astype(int).clip(0, GRID_WIDTH - 1)
    y = np.floor(centers[:, 1] / 4).astype(int).clip(0, GRID_HEIGHT - 1)
    points = np.column_stack(((x + .5) * 4, (y + .5) * 4))
    inside = ((points[:, None, :] >= truth[None, :, :2])
              & (points[:, None, :] < truth[None, :, 2:])).all(axis=2).any(axis=1)
    eligible = np.array([row["class"] == "person" for row in rows]) | ~inside
    return y * GRID_WIDTH + x, eligible


def best_candidate(raw, target):
    from ultralytics.utils.metrics import box_iou
    overlap = box_iou(raw[0], target[None]).flatten()
    qualified = overlap >= .5
    if not qualified.any() or not qualified[:P2_ANCHORS].any():
        raise RuntimeError("Selected person needs an IoU>=.5 candidate on P2")
    overall = int(raw[1][1].masked_fill(~qualified, -1).argmax())
    p2 = int(raw[1][1, :P2_ANCHORS].masked_fill(~qualified[:P2_ANCHORS], -1).argmax())
    return p2, overall, overlap


def record_target(row, observations, captures, models, target):
    """Evaluate both models at both selected physical P2 grid positions."""
    import numpy as np
    import torch
    best = {name: best_candidate(observations[name], target) for name in MODELS}
    records, vectors = [], []
    for name in MODELS:
        overall = best[name][1]
        archived_score = float(row[name + "_raw_qualified_score"])
        if abs(float(observations[name][1][1, overall]) - archived_score) > .003:
            raise RuntimeError(f"{name} qualified score did not reproduce its archive")
    for position_source in MODELS:
        anchor = best[position_source][0]
        gy, gx = divmod(anchor, GRID_WIDTH)
        px, py = (gx + .5) * 4, (gy + .5) * 4
        for name in MODELS:
            capture = captures[name]
            readout = models[name].head[-1].cv3[0][-1]
            hidden = capture["CLS_BLOCK2"][0, :, gy, gx]
            weights = readout.weight[1, :, 0, 0]
            dot = float(torch.dot(weights, hidden))
            bias = float(readout.bias[1])
            logit = float(capture["LOGITS"][0, 1, gy, gx])
            score = float(observations[name][1][1, anchor])
            entry = {
                "rgb": row["rgb"], "target_index": int(row["target_index"]), "video": row["video"],
                "short_edge_px": float(row["short_edge_px"]), "model": name,
                "position_source": position_source, "prediction_index": anchor,
                "cell_x": gx, "cell_y": gy, "point_x": px, "point_y": py,
                "grid_center_inside_gt": bool(target[0] <= px < target[2] and target[1] <= py < target[3]),
                "person_score": score, "person_logit": logit,
                "iou": float(best[name][2][anchor]), "qualified_iou_ge_050": bool(best[name][2][anchor] >= .5),
                "readout_bias": bias, "hidden_weight_dot": dot,
                "operator_weighted_response": logit - bias,
                "hidden_l2_norm": float(hidden.norm()), "readout_weight_l2_norm": float(weights.norm()),
                "hidden_readout_cosine": dot / max(float(hidden.norm() * weights.norm()), 1e-8),
                "own_best_p2_index": best[name][0], "own_best_overall_index": best[name][1],
                "own_best_overall_is_p2": best[name][1] < P2_ANCHORS,
                "logit_reconstruction_abs_error": abs(logit - dot - bias),
            }
            records.append(entry)
            vectors.append({stage: capture[stage][0, :, gy, gx].cpu().numpy().copy() for stage in STAGES})
    return records, vectors


def summarize_trace(rows):
    result = {}
    for cohort, group in {
        "all_33": rows,
        "video2": [row for row in rows if row["video"] == "video2"],
        "other_videos": [row for row in rows if row["video"] != "video2"],
    }.items():
        result[cohort] = {}
        for position in MODELS:
            selected = {name: {key(row): row for row in group
                              if row["position_source"] == position and row["model"] == name}
                        for name in MODELS}
            pairs = [(selected["R1"][item], selected["A"][item]) for item in selected["R1"]]
            qualified_pairs = [(r1, a) for r1, a in pairs
                               if r1["qualified_iou_ge_050"] and a["qualified_iou_ge_050"]]
            result[cohort][position + "_selected_position"] = {
                "targets": len(pairs),
                "R1_score_median": median(r1["person_score"] for r1, _ in pairs),
                "A_score_median": median(a["person_score"] for _, a in pairs),
                "A_score_lower": sum(a["person_score"] < r1["person_score"] for r1, a in pairs),
                "median_logit_A_minus_R1": median(a["person_logit"] - r1["person_logit"] for r1, a in pairs),
                "median_dot_A_minus_R1": median(a["hidden_weight_dot"] - r1["hidden_weight_dot"] for r1, a in pairs),
                "median_operator_response_A_minus_R1": median(
                    a["operator_weighted_response"] - r1["operator_weighted_response"] for r1, a in pairs),
                "readout_bias_A_minus_R1": pairs[0][1]["readout_bias"] - pairs[0][0]["readout_bias"],
                "R1_qualified": sum(r1["qualified_iou_ge_050"] for r1, _ in pairs),
                "A_qualified": sum(a["qualified_iou_ge_050"] for _, a in pairs),
                "both_qualified_targets": len(qualified_pairs),
                "R1_score_median_both_qualified": median(r1["person_score"] for r1, _ in qualified_pairs) if qualified_pairs else None,
                "A_score_median_both_qualified": median(a["person_score"] for _, a in qualified_pairs) if qualified_pairs else None,
                "A_score_lower_both_qualified": sum(a["person_score"] < r1["person_score"] for r1, a in qualified_pairs),
                "median_logit_A_minus_R1_both_qualified": median(a["person_logit"] - r1["person_logit"] for r1, a in qualified_pairs) if qualified_pairs else None,
            }
    return result


def evaluate_probes(output, features, metadata, trace_rows, trace_vectors, selected):
    import numpy as np
    report, target_rows = {}, []
    selected_keys = {key(row) for row in selected}
    for name in MODELS:
        report[name] = {}
        for stage in STAGES:
            samples = {}
            for split in ("train", "val", "test"):
                valid = features[split]["eligible"]
                samples[split] = (features[split][name][stage][valid], features[split]["labels"][valid])
            choices = []
            for alpha in (.001, .01, .1, 1.0):
                probe = fit_probe(*samples["train"], alpha)
                metric = balanced_accuracy(samples["val"][1], predict_probe(probe, samples["val"][0]))
                choices.append((metric["balanced_accuracy"], alpha, probe))
            val_accuracy, alpha, probe = max(choices, key=lambda item: item[0])
            scores = predict_probe(probe, features["test"][name][stage])
            valid = features["test"]["eligible"]
            stats = balanced_accuracy(features["test"]["labels"][valid], scores[valid])
            masks = {
                "all_33": np.array([key(row) in selected_keys for row in metadata["test"]]),
                "video2": np.array([key(row) in selected_keys and Path(row["rgb"]).stem.startswith("video2_frame_")
                                   for row in metadata["test"]]),
            }
            stats["selected_cohorts"] = {}
            for cohort, mask in masks.items():
                stats["selected_cohorts"][cohort] = {
                    "targets": int(mask.sum()), "recognized": int((scores[mask].argmax(axis=1) == 1).sum())}
            result = {"selected_alpha": alpha, "val_balanced_accuracy": val_accuracy,
                      "test_at_roi_centers": stats, "test_at_prediction_positions": {}}
            for position in MODELS:
                indices = [i for i, row in enumerate(trace_rows) if row["model"] == name and row["position_source"] == position]
                vectors = np.stack([trace_vectors[i][stage] for i in indices])
                predicted = predict_probe(probe, vectors)
                conditions = {}
                for cohort in ("all_33", "video2", "other_videos"):
                    local = [i for i, original in enumerate(indices) if cohort == "all_33"
                             or (trace_rows[original]["video"] == "video2") == (cohort == "video2")]
                    conditions[cohort] = {
                        "targets": len(local), "recognized": int((predicted[local].argmax(axis=1) == 1).sum())}
                result["test_at_prediction_positions"][position] = conditions
                for i, original in enumerate(indices):
                    row = trace_rows[original]
                    target_rows.append({
                        "rgb": row["rgb"], "target_index": row["target_index"], "video": row["video"],
                        "model": name, "position_source": position, "stage": stage,
                        "person_prediction": int(predicted[i].argmax()),
                        "person_minus_background_readout": float(predicted[i, 1] - predicted[i, 0]),
                        "actual_detector_person_score": row["person_score"],
                    })
            report[name][stage] = result
    write_json(output / "stage_probes.json", report)
    write_csv(output / "selected_stage_probe_predictions.csv", target_rows)
    return report


def run(output, uuid, check, targets_only):
    import numpy as np
    import torch
    from ultralytics.nn.tasks import attempt_load_one_weight
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    selected, _, cutoff = identify_targets()
    selected_by_frame = defaultdict(list)
    for row in selected:
        selected_by_frame[row["rgb"]].append(row)
    reference_summary = json.loads((R1_FEATURES / "summary.json").read_text())
    reference_manifest = json.loads((REFERENCE / "manifest.json").read_text())
    archive = load_archives()["A"]
    if sha256(R1) != reference_summary["weights_sha256"] or archive.manifest()["weights_sha256"] != reference_manifest["weights"]["A"]["weights_sha256"]:
        raise RuntimeError("Audited detector weights changed")
    paths = {name: Path(archive.data[name]) for name in ("train", "val")}
    paths["test"] = Path(reference_manifest["splits"]["official_test"]["path"])
    for split, path in paths.items():
        if sha256(path) != reference_summary["split_sha256"][split]:
            raise RuntimeError(f"{split} list changed")
    write_csv(output / "selected_low_score_33.csv", selected)
    models = {"R1": attempt_load_one_weight(str(R1), device=device, fuse=True)[0].eval(),
              "A": archive.model(device).eval()}
    for name, model in models.items():
        if model.fusion_type != "concat" or model.resolution_ratio != (1 if name == "R1" else 2):
            raise RuntimeError("Unexpected same-layer detector")
        if model.stride.tolist() != [4., 8., 16., 32.]:
            raise RuntimeError("Expected P2-P5 prediction ordering")
    trace_rows, trace_vectors, features, metadata = [], [], {}, {}
    with ExitStack() as stack, torch.inference_mode():
        captures = {name: capture_stages(model, stack) for name, model in models.items()}
        for split, path in paths.items():
            if targets_only and split != "test":
                continue
            reference_rows = read_csv(R1_FEATURES / split / "region_metadata.csv")
            by_frame = defaultdict(list)
            for row in reference_rows:
                by_frame[row["rgb"]].append(row)
            frames = set(selected_by_frame) if targets_only else None
            if check:
                frames = ({next(row["rgb"] for row in selected if row["video"] == video)
                           for video in ("video2", "video3")} if split == "test"
                          else {next(rgb for rgb, rows in by_frame.items()
                                     if {row["class"] for row in rows} == {"person", "sampled_background"})})
            folder = output / split
            folder.mkdir()
            validators, loaders = {}, {}
            for name in MODELS:
                model_folder = folder / name
                model_folder.mkdir()
                ratio = 1 if name == "R1" else 2
                data = {**archive.data, "val": str(path), "resolution_ratio": ratio,
                        "ir_size": [480 // ratio, 640 // ratio]}
                validators[name], loaders[name] = validation_subset(replace(archive, data=data), frames, device, model_folder)
            if len(loaders["R1"].dataset) != len(loaders["A"].dataset):
                raise RuntimeError("Paired loaders differ")
            vectors = {name: {stage: [] for stage in STAGES} for name in MODELS}
            ordered, eligibility = [], []
            for step, batches in enumerate(zip(loaders["R1"], loaders["A"], strict=True), 1):
                prepared, observations = {}, {}
                rgb = None
                for name, batch in zip(MODELS, batches, strict=True):
                    validator = validators[name]
                    batch = validator.preprocess(batch)
                    info = validator._prepare_batch(0, batch)
                    if tuple(info["ori_shape"]) != IMAGE_SIZE or tuple(info["imgsz"]) != IMAGE_SIZE:
                        raise RuntimeError("Unexpected image coordinates")
                    current_rgb = batch["im_file"][0]
                    if rgb is not None and rgb != current_rgb:
                        raise RuntimeError("R1/A image order differs")
                    rgb = current_rgb
                    prepared[name] = info
                    entries = by_frame.get(rgb, [])
                    if not entries:
                        continue
                    truth = info["bbox"].cpu()
                    indices, eligible = center_indices(entries, truth.numpy())
                    captures[name].clear()
                    raw = models[name](batch["img"])
                    verify_capture(captures[name], raw, models[name].head[-1].cv3[0][-1])
                    if not targets_only:
                        tensor_indices = torch.tensor(indices, device=device)
                        for stage in STAGES:
                            points = captures[name][stage][0].flatten(1)[:, tensor_indices].T
                            vectors[name][stage].append(points.cpu().numpy())
                    if split == "test" and rgb in selected_by_frame:
                        observations[name] = trace_boxes(raw, info, validator, class_id=None)
                if not by_frame.get(rgb):
                    continue
                if not torch.equal(prepared["R1"]["bbox"], prepared["A"]["bbox"]) or not torch.equal(prepared["R1"]["cls"], prepared["A"]["cls"]):
                    raise RuntimeError("R1/A annotations differ")
                ordered.extend(entries)
                eligibility.extend(eligible.tolist())
                if split == "test" and rgb in selected_by_frame:
                    for row in selected_by_frame[rgb]:
                        index = int(row["target_index"])
                        target = prepared["A"]["bbox"][index].cpu()
                        saved = torch.tensor([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
                        if int(prepared["A"]["cls"][index]) != 1 or (target - saved).abs().max() > .002:
                            raise RuntimeError("Selected archived target changed")
                        records, local_vectors = record_target(row, observations, captures, models, target)
                        trace_rows.extend(records)
                        trace_vectors.extend(local_vectors)
                if step % 250 == 0 or step == len(loaders["A"].dataset):
                    print(f"{split}: {step}/{len(loaders['A'].dataset)} paired R1/A forwards", flush=True)
            metadata[split] = ordered
            features[split] = {"labels": np.array([int(row["class"] == "person") for row in ordered]),
                               "eligible": np.array(eligibility, dtype=bool)}
            write_csv(folder / "region_metadata.csv", ordered)
            if not targets_only:
                for name in MODELS:
                    features[split][name] = {stage: np.concatenate(vectors[name][stage]) for stage in STAGES}
                    np.savez_compressed(folder / (name + "_center_features.npz"), **features[split][name],
                                        labels=features[split]["labels"], probe_eligible=features[split]["eligible"])
            if frames is None and ordered != reference_rows:
                raise RuntimeError("Full extraction changed archived ROI order")
    write_csv(output / "prediction_position_trace.csv", trace_rows)
    np.savez_compressed(output / "prediction_position_features.npz",
                        **{stage: np.stack([row[stage] for row in trace_vectors]) for stage in STAGES})
    if not check and len(trace_rows) != 132:
        raise RuntimeError("Expected 33 targets, two positions, two models")
    summary = {
        "smoke_test": check, "targets_only": targets_only, "selected_targets": len(trace_rows) // 4,
        "trace": summarize_trace(trace_rows), "stages": list(STAGES), "threshold": cutoff,
        "point_probe_definition": "TRAIN ROI-center stride-4 cell features; independently fitted per model/stage, VAL selects regularization, TEST evaluates centers and both models' selected P2 positions",
        "background_definition": "Reuse archived annotation-excluding ROIs; exclude a background sample when its sampled cell center lies inside any GT box",
        "interpretation": "Ridge readouts diagnose feature readability. Actual personnel probability exists at the final 1x1 classifier followed by sigmoid. R1/A independently trained. Intermediate readout values are not detector probabilities.",
        "split_samples": {split: {"person": int((item["labels"] == 1).sum()),
                                  "background": int((item["labels"] == 0).sum()),
                                  "excluded_background_centers": int((~item["eligible"]).sum())}
                          for split, item in features.items()},
        "weights_sha256": {"R1": sha256(R1), "A": archive.manifest()["weights_sha256"]},
        "split_sha256": {split: sha256(path) for split, path in paths.items()},
        "reference_region_sha256": {split: sha256(R1_FEATURES / split / "region_metadata.csv") for split in paths},
        "script_sha256": sha256(Path(__file__)), "gpu_uuid": uuid,
        "logit_validation": {
            "method": "Same-shape conv2d using the production backend and precision",
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "point_dot_residual": "CSV logit_reconstruction_abs_error measures the separate FP32 dot versus the actual operator logit; operator_weighted_response equals actual logit minus bias",
        },
    }
    if not targets_only:
        evaluate_probes(output, features, metadata, trace_rows, trace_vectors, selected)
        summary["probe_results"] = "stage_probes.json"
    write_json(output / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("smoke_test", "targets_only", "selected_targets")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--targets-only", action="store_true")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    if args.check and args.targets_only:
        parser.error("--check exercises all split and probe stages")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="person_p2_path_check_") as folder:
            run(Path(folder), uuid, True, False)
        backend = "GPU" if uuid else "CPU"
        print(f"{backend} paired-forward, logit and probe check passed.", flush=True)
        return
    prefix = "person_p2_path_targets_" if args.targets_only else "person_p2_path_features_"
    output = Path(mkdtemp(prefix=prefix, dir=BASE))
    print(f"Output directory: {output}", flush=True)
    run(output, uuid, False, args.targets_only)
    print(f"Completed: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
