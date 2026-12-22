"""Replay and compare the known 33 low-score people across archived layouts."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp

from compare_a_person_p2 import identify_targets
from evaluate_cross_layouts import detector_archives, read_json
from evaluate_ab_cocoeval import write_json
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, IMAGE_SIZE, trace_boxes


def run(output):
    import numpy as np
    import torch
    from ultralytics.utils.metrics import box_iou

    torch.set_num_threads(2)
    targets, _, cutoff = identify_targets()
    frames = defaultdict(list)
    for row in targets:
        frames[row["rgb"]].append(row)
    test = read_json(BASE / "ab_cocoeval_val_test_h4twpktl/manifest.json")["splits"]["official_test"]["path"]
    packed = {}
    counts = None
    archives = detector_archives()
    for name, detector in archives.items():
        model = detector.model(torch.device("cpu")).eval()
        folder = output / name
        folder.mkdir()
        validator, loader = validation_subset(
            replace(detector, data={**detector.data, "val": test}), frames, torch.device("cpu"), folder,
        )
        raw_by_target = {}
        grid_shapes = None
        with torch.inference_mode():
            for batch in loader:
                batch = validator.preprocess(batch)
                image = batch["im_file"][0]
                prepared = validator._prepare_batch(0, batch)
                if tuple(prepared["imgsz"]) != IMAGE_SIZE or tuple(prepared["ori_shape"]) != IMAGE_SIZE:
                    raise RuntimeError("Unexpected image geometry")
                output_tensor = model(batch["img"])
                shapes = [list(feature.shape[-2:]) for feature in output_tensor[1]]
                if grid_shapes is not None and grid_shapes != shapes:
                    raise RuntimeError("Prediction grids changed between frames")
                grid_shapes = shapes
                boxes, scores, after = trace_boxes(output_tensor, prepared, validator, class_id=None)
                for row in frames[image]:
                    index = int(row["target_index"])
                    target = prepared["bbox"][index:index+1].cpu()
                    saved = torch.tensor([[float(row[f]) for f in ("x1", "y1", "x2", "y2")]])
                    if int(prepared["cls"][index]) != 1 or (target - saved).abs().max() > .002:
                        raise RuntimeError(f"Target mismatch: {image} id {index}")
                    after_people = after[after[:, 5] == 1]
                    post_overlap = box_iou(after_people[:, :4], target).flatten()
                    post_qualified = post_overlap >= .5
                    raw_scores = scores[1]
                    overlap = box_iou(boxes, target).flatten()
                    if name == "A":
                        if not (overlap >= .5).any() or abs(float(raw_scores[overlap >= .5].max()) -
                                                              float(row["A_raw_qualified_score"])) > .003:
                            raise RuntimeError("A baseline raw score did not reproduce")
                    raw_by_target[(image, index)] = (
                        raw_scores.numpy(), overlap.numpy(),
                        float(after_people[post_qualified, 4].max()) if post_qualified.any() else -1.,
                    )
        if len(raw_by_target) != 33:
            raise RuntimeError(f"{name}: did not replay all 33 targets")
        if counts is not None and counts != grid_shapes:
            raise RuntimeError(f"Decoded grid ordering differs for {name}")
        counts = grid_shapes
        ordered = [raw_by_target[(row["rgb"], int(row["target_index"]))] for row in targets]
        for column, field in enumerate(("score", "iou", "post_qualified_best")):
            packed[f"{name}_{field}"] = np.stack([item[column] for item in ordered])
        print(f"{name}: replayed 33 archived targets", flush=True)
    np.savez_compressed(output / "raw_candidates.npz", **packed)
    write_json(output / "raw_manifest.json",
               {"threshold": cutoff, "grid_shapes_hw": counts, "targets": targets,
                "models": list(archives), "device": "cpu",
                "matching_iou": .50, "scope": "All 33 reported fixed-threshold A low-score personnel cases"})
    print(f"Raw replay completed: {output}", flush=True)


if __name__ == "__main__":
    from tools.ratio2_complement_runtime import configure_cuda_visibility
    configure_cuda_visibility(None, False, cpu=True)
    output = Path(mkdtemp(prefix="cross_layout_raw_", dir=BASE))
    print(f"Raw replay directory: {output}", flush=True)
    run(output)
