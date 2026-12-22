"""Replay score and box substitutions through actual NMS for the 33 target cases."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_a_person_p2 import identify_targets
from evaluate_cross_layouts import detector_archives, read_json
from evaluate_ab_cocoeval import write_json
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, associate, IMAGE_SIZE


def run(output):
    import torch

    torch.set_num_threads(2)
    device = torch.device("cpu")
    targets, _, cutoff = identify_targets()
    frames = defaultdict(list)
    for row in targets:
        frames[row["rgb"]].append(row)
    test = read_json(BASE / "ab_cocoeval_val_test_h4twpktl/manifest.json")["splits"]["official_test"]["path"]
    archives = detector_archives()
    models = {name: archive.model(device).eval() for name, archive in archives.items()}
    baseline = archives["A"]
    records = []

    def matched_people(validator, prepared, decoded):
        # NMS is in-place for some builds, so keep the original model outputs.
        after = validator._prepare_pred(validator.postprocess(decoded.clone())[0], prepared).cpu()
        truth, labels = prepared["bbox"].cpu(), prepared["cls"].cpu()
        return {index: (score, overlap) for label, score, index, overlap in
                associate(after, truth, labels, range(len(truth))) if label == "person" and index is not None}

    with TemporaryDirectory(prefix="cross_layout_nms_cache_") as cache, torch.inference_mode():
        validator, loader = validation_subset(replace(baseline, data={**baseline.data, "val": test}),
                                              frames, device, Path(cache))
        for batch in loader:
            batch = validator.preprocess(batch)
            image = batch["im_file"][0]
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["imgsz"]) != IMAGE_SIZE or tuple(prepared["ori_shape"]) != IMAGE_SIZE:
                raise RuntimeError("Unexpected decoded image geometry")
            raw = {}
            shapes = None
            for name, model in models.items():
                pred, maps = model(batch["img"])
                model_shapes = [tuple(feat.shape[2:]) for feat in maps]
                if shapes is not None and model_shapes != shapes:
                    raise RuntimeError("Prediction grids differ")
                shapes = model_shapes
                raw[name] = pred
            base = raw.pop("A")
            baseline_hits = matched_people(validator, prepared, base)
            for name, cross in raw.items():
                score_only = base.clone()
                score_only[:, 5] = cross[:, 5]
                box_only = base.clone()
                box_only[:, :4] = cross[:, :4]
                score_and_box = box_only.clone()
                score_and_box[:, 5] = cross[:, 5]
                variants = {"A": baseline_hits, "cross": matched_people(validator, prepared, cross),
                            "person_score_only": matched_people(validator, prepared, score_only),
                            "box_only": matched_people(validator, prepared, box_only),
                            "person_score_and_box": matched_people(validator, prepared, score_and_box)}
                for row in frames[image]:
                    index = int(row["target_index"])
                    records.append({
                        "rgb": image, "target_index": index, "layout": name,
                        "matched": {key: list(values[index]) if index in values else None
                                    for key, values in variants.items()},
                    })
    if len(records) != 33 * (len(archives) - 1):
        raise RuntimeError("Incomplete NMS replay")
    write_json(output, {"original_threshold": cutoff, "records": records,
                        "maps": "Verified identical decoded grids, matched by confidence after standard NMS",
                        "substitution": "A detections preserve A fire scores; replace only person scores, only box geometry, or both"})
    print(f"NMS substitution completed: {output}", flush=True)


if __name__ == "__main__":
    import argparse
    from tools.ratio2_complement_runtime import configure_cuda_visibility

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    configure_cuda_visibility(None, False, cpu=True)
    run(args.output)
