"""Evaluate independent B-based experiments on Protocol A validation or official test."""

import argparse
from dataclasses import dataclass, replace
from itertools import islice
import json
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from tools.ratio2_complement_runtime import (
    EVAL_CONF,
    EVAL_IOU,
    MAX_DET,
    check_cuda_visibility,
    configure_cuda_visibility,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
B_RUN = PROJECT_ROOT / "runs/detect/ratio2_ab_20261203_170823_4ydl4l5b"
L_RUN = PROJECT_ROOT / "runs/detect/ratio2_l_03ixjetz"
PEAK_RUN = PROJECT_ROOT / "runs/detect/ratio2_B_peak_o78uegp2"
ARCHIVED_L_OUT = PROJECT_ROOT / "runs/detect/ratio2_complements_013_1k1YBHw8/B_L_out_2ox9h4or"
EXPERIMENTS = {
    "B": "ratio2_cross_layer_concat",
    "L": "ratio2_cross_layer_p35",
    "B_peak": "ratio2_cross_layer_ir_p2_peak_preserve",
}
L_OUTPUT_GROUPS = ("B_L_out", "B_L_peakbox", "B_L_hotROI")
ROI_GROUPS = ("B_IR_roi", "B_L_hotROI")
GROUPS = ("B", "B_L_out", "B_P4_score", "B_IR_roi", "B_L_peakbox", "B_L_hotROI")
ARCHIVED_B_SHA256 = "198219e5ae1194489287d30a968e6505f3d2acb8c3df2cc64b2c722a1a5eae2c"
ARCHIVED_B_VAL_SHA256 = "21de8ffb0cc8e5d327e65eb420e932dcacdb136e9cb0aac045c70d5f92eeb5ed"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="Use internal validation (default) or the official Protocol A test list.")
    parser.add_argument("--reference-run", type=Path, default=B_RUN)
    parser.add_argument("--l-run", type=Path, default=L_RUN)
    parser.add_argument("--peak-run", type=Path, default=PEAK_RUN)
    parser.add_argument("--roi-detector", choices=("B", "B_peak"), default="B",
                        help="Crop detector for B_L_hotROI. Defaults to B.")
    parser.add_argument("--score-weights", type=Path, help="Trained B_P4_score sidecar.")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs/detect")
    parser.add_argument("--gpu-uuid", help="Full physical GPU UUID. Defaults to CPU.")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--roi-count", type=int, choices=range(1, 9), metavar="1..8",
                        help="Defaults to one window for B_L_hotROI and two for B_IR_roi.")
    parser.add_argument("--roi-scale", type=float, default=0.5)
    parser.add_argument("--roi-min-contrast", type=float, default=0.03)
    parser.add_argument("--roi-conf", type=float, default=0.10)
    parser.add_argument("--smoke-images", type=int, help="Run a bounded CPU check on at most 32 archived images.")
    parser.add_argument("--dry-run", action="store_true", help="Check manifests and paths without inference.")
    args = parser.parse_args()
    if args.smoke_images is not None and (not 1 <= args.smoke_images <= 32 or args.gpu_uuid):
        parser.error("--smoke-images must be in 1..32 and uses CPU.")
    if args.group == "B_P4_score" and args.score_weights is None:
        parser.error("B_P4_score requires --score-weights; train the sidecar with tools.ratio2_p4_score.")
    if args.allow_shared_gpu and not args.gpu_uuid:
        parser.error("--allow-shared-gpu requires --gpu-uuid.")
    if args.roi_detector != "B" and args.group != "B_L_hotROI":
        parser.error("--roi-detector B_peak only applies to B_L_hotROI.")
    if args.roi_count is None:
        args.roi_count = 1 if args.group == "B_L_hotROI" else 2
    if args.group in ROI_GROUPS and (
        not 0 < args.roi_scale < 1 or not 0 < args.roi_min_contrast <= 1 or not EVAL_CONF <= args.roi_conf <= 1
    ):
        parser.error("Invalid ROI crop scale, contrast, or confidence.")
    try:
        configure_cuda_visibility(args.gpu_uuid, args.allow_shared_gpu, cpu=args.dry_run or not args.gpu_uuid)
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    CLI_ARGS = parse_args()

# Ultralytics can query the CUDA device at import time.
import torch  # noqa: E402

from tools.ratio2_ab_diagnostics import (  # noqa: E402
    FireDiagnosticsValidator,
    load_data,
    write_json,
    write_validation_results,
)
from tools.run_ratio2_extensions import (  # noqa: E402
    DATA_CONTRACT_FIELDS,
    sha256,
    verify_data_contract,
)
from ultralytics.nn.tasks import attempt_load_one_weight  # noqa: E402
from ultralytics.utils.ops import Profile, non_max_suppression  # noqa: E402


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ArchivedDetector:
    config: Path
    data: dict
    weights: Path
    split_hashes: dict

    @classmethod
    def load(cls, root, group):
        root = root.resolve(strict=True)
        run = root / group
        training = read_json(run / "experiment_manifest.json")
        reference = read_json(root / "comparison_manifest.json")
        if training["experiment"] != EXPERIMENTS[group] or reference["groups"].get(group) != EXPERIMENTS[group]:
            raise ValueError(f"{root} is not a Protocol A reference run for {group}.")
        config = root / f"{group}_data.yaml"
        data = load_data(config, Path(training["data_root"]).resolve(strict=True))
        verify_data_contract(data, training["resolved_data"])
        if data["names"] != {0: "fire", 1: "person"} or data["input_channels"] != 6:
            raise ValueError(f"{config} must use paired input with fire=0 and person=1.")
        split_hashes = {key: sha256(data[key]) for key in ("train", "val")}
        if any(digest != reference[f"{key}_list_sha256"] for key, digest in split_hashes.items()):
            raise ValueError(f"The split lists under {root} differ from their archived digests.")
        return cls(config, data, (run / "weights/best.pt").resolve(strict=True), split_hashes)

    def model(self, device):
        model, _ = attempt_load_one_weight(str(self.weights), device=device, fuse=True)
        if model.names != {0: "fire", 1: "person"} or getattr(model, "resolution_ratio", None) != 2:
            raise ValueError(f"{self.weights} is not a compatible two-class, 2:1 detector.")
        return model

    def compatible_with(self, other):
        config_fields = set(DATA_CONTRACT_FIELDS) - {"train", "val"}
        if self.split_hashes != other.split_hashes or any(
            self.data.get(key) != other.data.get(key) for key in config_fields
        ):
            raise ValueError("Detector archives must use identical pair settings, training and validation lists.")

    def manifest(self):
        return {
            "config": str(self.config),
            "weights": str(self.weights),
            "weights_sha256": sha256(self.weights),
            "split_sha256": self.split_hashes,
        }


def keep_b_person_and_aux_fire(base_detections, aux_detections, max_det):
    """Route whole scored boxes by class, reserving all original B person slots."""
    routed = []
    for base, aux in zip(base_detections, aux_detections, strict=True):
        persons = base[base[:, 5] == 1]
        fire = aux[aux[:, 5] == 0]
        fire = fire[fire[:, 4].argsort(descending=True, stable=True)[:max(0, max_det - len(persons))]]
        boxes = torch.cat((persons, fire))
        routed.append(boxes[boxes[:, 4].argsort(descending=True, stable=True)])
    return routed


def auxiliary_fire_detections(raw):
    """Apply the candidate budget to auxiliary fire after selecting its class."""
    return non_max_suppression(
        raw, EVAL_CONF, EVAL_IOU, classes=[0], multi_label=True, max_det=MAX_DET, in_place=False,
    )


def read_score_metadata(path, base, manifest):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["base_sha256"] != manifest["B"]["weights_sha256"] or any(
        state[f"{key}_list_sha256"] != digest for key, digest in base.split_hashes.items()
    ):
        raise ValueError("The score checkpoint belongs to a different B checkpoint or split.")
    return {
        "weights": str(path),
        "weights_sha256": sha256(path),
        "trained_steps": int(state["trained_steps"]),
        "loss": state.get("fit", {}).get("loss"),
    }


def configure_predictors(args, base_model, expert, device, peak_model=None):
    """Return the global B/auxiliary forwards and an optional local fire detector."""
    if args.group == "B_P4_score":
        from tools.ratio2_p4_score import P4ScorePredictor

        scorer = P4ScorePredictor(base_model, args.score_weights)
        return scorer.predict_with_base, None

    expert_model = expert.model(device) if expert is not None else None

    def forward(images):
        return base_model(images), expert_model(images) if expert_model is not None else None

    if args.group in ROI_GROUPS:
        from tools.ratio2_ir_roi import IRROIPredictor

        local_model = IRROIPredictor(
            base_model, max_rois=args.roi_count, crop_scale=args.roi_scale,
            min_contrast=args.roi_min_contrast, roi_conf=args.roi_conf,
            nms_iou=EVAL_IOU, max_det=MAX_DET, roi_model=peak_model,
            uncovered_hotspot_only=args.group == "B_L_hotROI",
        )
        return forward, local_model
    return forward, None


@torch.inference_mode()
def evaluate(args, base, expert, device, output, peak=None, *, split="val"):
    validator = FireDiagnosticsValidator(
        save_dir=output,
        args={
            "split": split, "imgsz": [480, 640], "batch": 1, "workers": 0,
            "half": False, "conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET,
            "plots": False, "rect": True,
        },
    )
    validator.device = device
    validator.training = False
    validator.data = {**base.data, "cache_dir": str(output.parent / "cache")}
    model = base.model(device)
    validator.stride = max(int(model.stride.max()), 32)
    loader = validator.get_dataloader(validator.data[split], 1)
    split_count = sum(bool(line.strip()) for line in Path(base.data[split]).read_text().splitlines())
    if len(loader.dataset) != split_count:
        raise ValueError(f"The paired loader retained {len(loader.dataset)} of {split_count} {split} images.")
    validator.dataloader = loader
    validator.init_metrics(model)
    peak_model = peak.model(device) if peak is not None else None
    forward, local = configure_predictors(args, model, expert, device, peak_model)
    peakbox_stats = None
    if args.group == "B_L_peakbox":
        from tools.ratio2_peakbox import replace_peakbox_coordinates
        peakbox_stats = {"frames_refined": 0, "boxes_replaced": 0}
    if args.smoke_images is None:
        inputs = torch.zeros(1, 6, 480, 640, device=device)
        raw, _ = forward(inputs)
        validator.postprocess(raw)  # Keep first-use setup out of the timing.
        if peakbox_stats is not None:
            auxiliary_fire_detections(peak_model(inputs))

    preprocess, inference, postprocess, roi = [Profile(device=device) for _ in range(4)]
    limit = split_count if args.smoke_images is None else min(args.smoke_images, split_count)
    for index, batch in enumerate(islice(loader, limit), start=1):
        with preprocess:
            batch = validator.preprocess(batch)
        images = batch["img"]
        with inference:
            raw_base, raw_aux = forward(images)
            raw_peak = peak_model(images) if peakbox_stats is not None else None
        with postprocess:
            detections = validator.postprocess(raw_base)
            if raw_aux is not None and raw_aux is not raw_base:
                detections = keep_b_person_and_aux_fire(detections, auxiliary_fire_detections(raw_aux), MAX_DET)
            if raw_peak is not None:
                donors = auxiliary_fire_detections(raw_peak)
                for i, (prediction, donor) in enumerate(zip(detections, donors, strict=True)):
                    detections[i], changed = replace_peakbox_coordinates(
                        prediction, donor, images.shape[-2:], batch["ori_shape"][i], batch["ratio_pad"][i],
                        nms_iou=EVAL_IOU,
                    )
                    peakbox_stats["frames_refined"] += int(changed > 0)
                    peakbox_stats["boxes_replaced"] += changed
        if local is not None:
            with roi:
                if args.group == "B_L_hotROI":
                    geometry = list(zip(batch["ori_shape"], batch["ratio_pad"], strict=True))
                    detections = local(images, detections, image_geometry=geometry)
                else:
                    detections = local(images, detections)
        validator.update_metrics(detections, batch)
        if index % 100 == 0:
            print(f"{args.group}: {index}/{limit} {split} images", flush=True)
    if validator.seen != limit:
        raise RuntimeError(f"Processed {validator.seen} of {limit} expected images.")
    if not validator.stats["target_cls"]:
        raise RuntimeError(f"The selected {split} images have no usable predictions or target boxes.")
    validator.get_stats()
    timings = {
        "preprocess": preprocess.t, "inference": inference.t, "postprocess": postprocess.t,
        "roi_recheck": roi.t,
    }
    validator.speed.update({name: elapsed * 1000 / validator.seen for name, elapsed in timings.items()})
    validator.finalize_metrics()
    result_split = "official_test" if split == "test" else "internal_val"
    if args.smoke_images is not None:
        result_split += "_smoke"
    metrics_filename = "test_metrics.json" if split == "test" else "internal_val_metrics.json"
    write_validation_results(validator, split=result_split, metrics_filename=metrics_filename)
    result_path = output / metrics_filename
    result = read_json(result_path)
    metric = validator.metrics.box
    result["mAP50"] = float(metric.map50)
    rows = {int(class_id): i for i, class_id in enumerate(metric.ap_class_index)}
    for class_id, name in ((0, "fire"), (1, "person")):
        result[f"{name}_AP50-95"] = float(metric.all_ap[rows[class_id]].mean()) if class_id in rows else None
    if 1 in rows:
        result["person_AP75"] = float(metric.all_ap[rows[1], 5])
    result["group"] = args.group
    result["pipeline_ms_per_image"] = sum(validator.speed.values())
    result["roi_recheck_ms_per_image"] = validator.speed["roi_recheck"]
    if local is not None:
        result["roi_counts"] = dict(local.stats)
    if peakbox_stats is not None:
        result["peakbox_counts"] = peakbox_stats
    write_json(result_path, result)
    return result


def compare_archived_b(result, archive):
    """Compare accuracy only. Historical timings can be from a different GPU."""
    baseline = read_json(archive)
    comparable = (
        "split", "images", "small_fire_boxes", "small_fire_area_px2_lt",
        "error_confidence_min", "error_match_iou_min",
    )
    if any(result[key] != baseline[key] for key in comparable):
        raise ValueError(f"Validation scope differs from {archive}.")
    ap = ("mAP50-95", "mAP75", "fire_AP75", "small_fire_AP50-95", "small_fire_AP75")
    counts = ("small_fire_missed", "fire_false_positive_candidates")
    return {
        "baseline_metrics": str(archive),
        "delta_ap_percentage_points": {key: 100 * (result[key] - baseline[key]) for key in ap},
        "delta_counts": {key: result[key] - baseline[key] for key in counts},
    }


def has_archived_b_comparison(detector):
    return (
        Path(detector["config"]).parent == B_RUN.resolve()
        and detector["weights_sha256"] == ARCHIVED_B_SHA256
        and detector["split_sha256"]["val"] == ARCHIVED_B_VAL_SHA256
    )


def main(args):
    base = ArchivedDetector.load(args.reference_run, "B")
    manifest = {
        "group": args.group, "B": base.manifest(), "confidence": EVAL_CONF, "nms_iou": EVAL_IOU,
        "max_detections": MAX_DET, "size_hw": [480, 640], "batch": 1, "fp16": False, "rect": True,
        "gpu_uuid": args.gpu_uuid, "shared_gpu": args.allow_shared_gpu,
        "smoke_images": args.smoke_images, "evaluation_split": args.split,
    }
    archive = base.weights.parents[1] / "internal_val" / "internal_val_metrics.json"
    compare_to_archive = (
        args.split == "val" and args.smoke_images is None
        and archive.is_file() and has_archived_b_comparison(manifest["B"])
    )
    manifest["archived_b_metrics"] = str(archive) if compare_to_archive else None
    expert = None
    peak = None
    if args.group in L_OUTPUT_GROUPS:
        expert = ArchivedDetector.load(args.l_run, "L")
        base.compatible_with(expert)
        manifest["L"] = expert.manifest()
    if args.group == "B_L_peakbox" or args.roi_detector == "B_peak":
        peak = ArchivedDetector.load(args.peak_run, "B_peak")
        base.compatible_with(peak)
        manifest["B_peak"] = peak.manifest()
    if args.group == "B_L_peakbox":
        from tools.ratio2_peakbox import FIRE_CONF, MAX_L_AREA, MIN_L_AREA, MIN_PAIR_IOU
        manifest["peakbox"] = {
            "confidence_min": FIRE_CONF, "pair_iou_min": MIN_PAIR_IOU,
            "l_native_area_min": MIN_L_AREA, "l_native_area_max_exclusive": MAX_L_AREA,
            "skip_new_fire_overlap_above_iou": EVAL_IOU,
        }
    if args.group == "B_P4_score":
        args.score_weights = args.score_weights.resolve(strict=True)
        manifest["score_head"] = read_score_metadata(args.score_weights, base, manifest)
    if args.group in ROI_GROUPS:
        manifest["roi"] = {
            "max_rois": args.roi_count, "scale": args.roi_scale,
            "min_contrast": args.roi_min_contrast, "confidence": args.roi_conf,
            "detector": f"reuse_{args.roi_detector}_weights", "ir_input": "protocol_a_320x240",
        }
        if args.group == "B_L_hotROI":
            manifest["roi"].update(
                uncovered_hotspot_only=True, exclude_letterbox_padding=True, native_fire_area_max_exclusive=1024,
            )
    l_out_metrics = ARCHIVED_L_OUT / "internal_val" / "internal_val_metrics.json"
    compare_l_out = False
    if (
        args.split == "val" and args.smoke_images is None and args.group in {"B_L_peakbox", "B_L_hotROI"}
        and l_out_metrics.is_file() and (ARCHIVED_L_OUT / "run_manifest.json").is_file()
    ):
        prior = read_json(ARCHIVED_L_OUT / "run_manifest.json")
        compare_l_out = prior.get("group") == "B_L_out" and all(
            prior.get(key) == manifest[key]
            for key in ("B", "L", "confidence", "nms_iou", "max_detections", "size_hw", "batch", "fp16", "rect")
        )
        if compare_l_out:
            manifest["archived_b_l_out_metrics"] = str(l_out_metrics)
    if args.split == "test":
        test_list = (PROJECT_ROOT / "splits/rgbt3m_protocol_a/test.txt").resolve(strict=True)
        expected_pairs = sum(bool(line.strip()) for line in test_list.read_text(encoding="utf-8").splitlines())
        if expected_pairs != 3366:
            raise ValueError(f"Protocol A official test must contain 3366 pairs, found {expected_pairs}.")
        manifest["test_list"] = str(test_list)
        manifest["test_list_sha256"] = sha256(test_list)
        manifest["test_pairs"] = expected_pairs
        base = replace(base, data={**base.data, "test": str(test_list)})
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if args.gpu_uuid:
        check_cuda_visibility(args.gpu_uuid, torch.cuda.device_count())
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.group}_test_" if args.split == "test" else f"{args.group}_"
    if args.smoke_images:
        prefix += "smoke_"
    run_dir = Path(mkdtemp(prefix=prefix, dir=project))
    print(f"Output: {run_dir}", flush=True)
    manifest["git_head"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    manifest["git_status"] = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True)
    write_json(run_dir / "run_manifest.json", manifest)
    result_dir = run_dir / ("official_test" if args.split == "test" else "internal_val")
    result = evaluate(args, base, expert, device, result_dir, peak, split=args.split)
    if compare_l_out:
        write_json(run_dir / "delta_vs_archived_B_L_out.json", compare_archived_b(result, l_out_metrics))
    if compare_to_archive:
        write_json(run_dir / "delta_vs_archived_B.json", compare_archived_b(result, archive))
    elif args.split == "val" and args.smoke_images is None:
        print("Saved the current metrics. Automatic deltas require the recorded B checkpoint and validation list.")
    metrics_filename = "test_metrics.json" if args.split == "test" else "internal_val_metrics.json"
    print(f"Metrics: {result_dir / metrics_filename}", flush=True)


if __name__ == "__main__":
    main(CLI_ARGS)
