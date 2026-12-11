"""Frozen output routing, coordinate replacement, rescoring and ROI rechecks."""

from pathlib import Path

from tools.ratio2_lab.archive import Archive, load_detector, make_run, save_receipt
from tools.ratio2_lab.evaluate import evaluate
from tools.ratio2_lab.score import ScorePredictor, fit_score
from tools.ratio2_complement_runtime import EVAL_IOU, MAX_DET
from tools.ratio2_ir_roi import IRROIPredictor
from tools.ratio2_peakbox import MAX_L_AREA, MIN_L_AREA, MIN_PAIR_IOU, replace_peakbox_coordinates
from tools.run_ratio2_complements import auxiliary_fire_detections, keep_b_person_and_aux_fire
from tools.run_ratio2_extensions import sha256


def run_output(exp, archive, args, device):
    mode = exp.changes["mode"]
    primary_weights = Path(args.weights or archive.weights).resolve(strict=True)
    primary = load_detector(primary_weights, device)
    if primary.resolution_ratio != 2:
        raise ValueError("These output combinations require the 2:1 paired input.")

    def run(base, base_archive, base_path, donor=None, donor_archive=None, donor_path=None, tag=None):
        phase = f"{args.split}_{tag}" if tag else args.split
        output = make_run(exp.name, phase, args.output_root)
        score_weights = Path(args.score_weights).resolve(strict=True) if args.score_weights else None
        if score_weights is not None and mode != "score":
            raise ValueError("Score weights apply only to Fire_P4_score.")
        save_receipt(
            output, exp, base_archive, mode=mode, split=args.split, smoke_images=args.smoke_images,
            gpu_uuid=args.gpu_uuid,
            base={"weights": str(base_path), "sha256": sha256(base_path)},
            donor={"archive": donor_archive.receipt(), "weights": str(donor_path), "sha256": sha256(donor_path)}
            if donor_archive is not None else None,
            sidecar_sha256=sha256(score_weights) if score_weights else None,
            box_pairing={"minimum_pair_iou": MIN_PAIR_IOU, "base_area_range_px2": [MIN_L_AREA, MAX_L_AREA]}
            if mode == "box" else None,
        )
        if mode == "score" and args.fit_score:
            return fit_score(base, base_archive, output, args)

        stats = {}
        score = None
        roi = None
        if mode == "score":
            score = ScorePredictor(base, base_archive, score_weights)
            stats["identity_score_smoke"] = score_weights is None
        if mode == "roi":
            roi = IRROIPredictor(
                base, max_rois=args.roi_count, crop_scale=0.5, min_contrast=0.03, roi_conf=0.10,
                nms_iou=EVAL_IOU, max_det=MAX_DET, roi_model=donor, uncovered_hotspot_only=True,
            )
            stats["roi_counts"] = roi.stats
        if mode == "box":
            stats["box_replacement"] = {"frames": 0, "boxes": 0}

        def predictions(batch, validator):
            images = batch["img"]
            if score is not None:
                original, adjusted = score(images)
                kept = validator.postprocess(original)
                return kept if adjusted is original else keep_b_person_and_aux_fire(
                    kept, auxiliary_fire_detections(adjusted), MAX_DET
                )

            kept = validator.postprocess(base(images))
            if mode == "route":
                return keep_b_person_and_aux_fire(kept, auxiliary_fire_detections(donor(images)), MAX_DET)

            if mode == "box":
                donors = auxiliary_fire_detections(donor(images))
                updated = []
                for i, (frame, from_donor) in enumerate(zip(kept, donors, strict=True)):
                    revised, count = replace_peakbox_coordinates(
                        frame, from_donor, images.shape[-2:], batch["ori_shape"][i], batch["ratio_pad"][i],
                        nms_iou=EVAL_IOU,
                    )
                    updated.append(revised)
                    stats["box_replacement"]["frames"] += int(count > 0)
                    stats["box_replacement"]["boxes"] += count
                return updated

            geometry = list(zip(batch["ori_shape"], batch["ratio_pad"], strict=True))
            return roi(images, kept, image_geometry=geometry)

        return evaluate(base_archive, base, exp, args, output, predictions, stats)

    donors = [args.donor] if args.donor else exp.changes.get("donors", [])
    if not donors:
        return [run(primary, archive, primary_weights)]
    results = []
    for name in donors:
        donor_archive = Archive(name)
        archive.compatible_with(donor_archive)
        donor_path = Path(args.donor_weights or donor_archive.weights).resolve(strict=True)
        donor = load_detector(donor_path, device)
        if donor.resolution_ratio != 2:
            raise ValueError("Both checkpoints must use 2:1 inputs.")
        results.append(run(primary, archive, primary_weights, donor, donor_archive, donor_path, f"{archive.group}_with_{name}"))
        if mode == "box" and name == "B_mul":
            results.append(run(donor, donor_archive, donor_path, primary, archive, primary_weights, f"{name}_with_{archive.group}"))
        del donor
    return results
