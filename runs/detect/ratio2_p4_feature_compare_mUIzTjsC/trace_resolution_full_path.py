"""Trace paired R1/A backbone, fusion, and actual per-scale detector scores."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from tempfile import mkdtemp

import torch

from compare_a_person_p2 import R1_FEATURES, identify_targets, read_csv, spatial_metrics
from probe_fixed_r1_person_features import write_csv, write_json
from probe_p3_ir_detail import validation_subset
from trace_ab import BASE, IMAGE_SIZE, load_archives, trace_boxes
from trace_person_p2_path import R1, REFERENCE, decoded_tensor
from tools.run_ratio2_extensions import sha256
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils.metrics import box_iou

SCALES = ("P2", "P3", "P4", "P5")
MODELS = ("R1", "A")


def hooks(model, stack):
    maps = {}

    def save(name):
        def capture(_module, _args, output):
            maps[name] = output.detach()
        return capture

    def save_inputs(stage):
        def capture(_module, inputs):
            for modality, tensor in zip(("RGB", "IR_aligned"), inputs, strict=True):
                maps[f"{modality}_{stage}"] = tensor.detach()
        return capture

    def save_neck(stage):
        def capture(_module, inputs):
            maps[f"Neck_{stage}"] = inputs[0].detach()
        return capture

    stack.enter_context(model.backbone_ir[model.IR_P1_LAYER].register_forward_hook(save("IR_P1")))
    head = model.head[-1]
    for index, stage in enumerate(SCALES):
        fusion = model.fusion_convs[stage.lower()]
        native_index = model.FUSION_LAYER_INDICES[stage.lower()]
        stack.enter_context(model.backbone_ir[native_index].register_forward_hook(save(f"IR_{stage}")))
        stack.enter_context(fusion.register_forward_pre_hook(save_inputs(stage)))
        stack.enter_context(fusion.register_forward_hook(save(f"Fused_{stage}")))
        branch = head.cv3[index]
        stack.enter_context(branch.register_forward_pre_hook(save_neck(stage)))
        stack.enter_context(branch[-2].register_forward_hook(save(f"Hidden_{stage}")))
        stack.enter_context(branch[-1].register_forward_hook(save(f"Logit_{stage}")))
    return maps


def verify_logits(maps, raw):
    logits = torch.cat([maps[f"Logit_{s}"].flatten(2) for s in SCALES], dim=2)
    if not torch.allclose(logits.sigmoid(), decoded_tensor(raw)[:, 4:], atol=1e-6, rtol=1e-5):
        raise RuntimeError("Classification scale order does not match raw detector output")


def frame_regions(info, chain, names, reviewed):
    truth = info["bbox"].cpu()
    classes = info["cls"].cpu()
    regions = []
    for index, (label, box) in enumerate(zip(classes, truth, strict=True)):
        row = chain[index]
        base = {"target": str(index), "category": int(label), "kind": "annotation",
                "cohort": names.get(index, "all_other"), "roi": box.tolist()}
        if row:
            if (box - torch.tensor([float(row[k]) for k in ("x1", "y1", "x2", "y2")])).abs().max() > .002:
                raise RuntimeError("Archived annotation order changed")
            base["cohort"] = names.get(index, row["R1_detected"] + "/" + row["A_detected"])
        regions.append(base)
    for row in reviewed:
        regions.append({"target": str(row["id"]), "category": 1, "kind": "reviewed_nonperson",
                        "cohort": row["review"], "roi": row["box"]})
    return regions


def capture_spatial(maps, regions, truth):
    boxes = [row["roi"] for row in regions]
    blocked = truth.tolist() + [row["roi"] for row in regions if row["kind"] != "annotation"]
    return {name: (tuple(fmap.shape[-2:]), spatial_metrics(fmap[0], boxes, blocked))
            for name, fmap in maps.items() if not name.startswith(("Hidden_", "Logit_"))}


def candidate_trace(maps, scores, overlaps, scales, regions, model):
    offset = 0
    for index, stage in enumerate(SCALES):
        logits = maps[f"Logit_{stage}"][0]
        height, width = logits.shape[-2:]
        end = offset + height * width
        for i, region in enumerate(regions):
            category = region["category"]
            overlaps_here = overlaps[offset:end, i]
            scores_here = scores[category, offset:end]
            qualified = overlaps_here >= .5
            if qualified.any():
                scales[i][stage][model] = int(scores_here.masked_fill(~qualified, -1).argmax())
        offset = end


def readout_rows(regions, results, maps, models):
    offset = 0
    for scale_index, stage in enumerate(SCALES):
        height, width = maps["A"][f"Logit_{stage}"].shape[-2:]
        for i, region in enumerate(regions):
            selections = results["selections"][i][stage]
            x1, y1, x2, y2 = region["roi"]
            x = min(width - 1, max(0, int((x1 + x2) * width / 1280)))
            y = min(height - 1, max(0, int((y1 + y2) * height / 960)))
            for source, point in {"roi_center": y * width + x, **selections}.items():
                gy, gx = divmod(point, width)
                category = region["category"]
                for name in MODELS:
                    result = results[name]
                    logit = float(maps[name][f"Logit_{stage}"][0, category, gy, gx])
                    bias = float(models[name].head[-1].cv3[scale_index][-1].bias[category])
                    yield {"target": region["target"], "kind": region["kind"], "cohort": region["cohort"],
                           "category": category, "scale": stage, "point_source": source, "model": name,
                           "gx": gx, "gy": gy, "iou": float(result["iou"][offset + point, i]),
                           "score": float(result["scores"][category, offset + point]),
                           "logit": logit, "bias": bias, "weighted_response": logit - bias}
        offset += height * width


def intervention_rows(regions, results, model, image):
    """Further coarsen a single A fusion input and read the unchanged prediction index."""
    import torch.nn.functional as F

    targets = [(i, region) for i, region in enumerate(regions)
               if region["cohort"] == "same_threshold_low_score_33" or region["kind"] == "reviewed_nonperson"]
    if not targets:
        return
    base = results["A"]
    p2_points = [(i, region, results["selections"][i]["P2"]["A"])
                 for i, region in targets if "A" in results["selections"][i]["P2"]]

    for stage in SCALES:
        def coarsen(_module, inputs):
            rgb, ir = inputs
            height, width = ir.shape[-2:]
            coarse = F.adaptive_avg_pool2d(ir, (height // 2, width // 2))
            return rgb, F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)

        with model.fusion_convs[stage.lower()].register_forward_pre_hook(coarsen):
            decoded = decoded_tensor(model(image))[0]
        from ultralytics.utils.ops import xywh2xyxy
        for i, region, point in p2_points:
            category = region["category"]
            box = xywh2xyxy(decoded[:4, point].reshape(1, 4)).clone()
            box[:, (0, 2)].clamp_(0, 640)
            box[:, (1, 3)].clamp_(0, 480)
            score = float(decoded[4 + category, point])
            original = float(base["scores"][category, point])
            overlap = float(box_iou(box, box.new_tensor([region["roi"]]))[0, 0])
            yield {
                "target": region["target"], "kind": region["kind"], "cohort": region["cohort"],
                "ir_input": stage, "prediction_scale": "P2", "same_A_prediction_index": point,
                "baseline_score": original, "intervention_score": score, "score_delta": score - original,
                "baseline_iou": float(base["iou"][point, i]), "intervention_iou": overlap,
            }


def archive_review():
    folder = BASE / "person_fp_review_kzpkjae1"
    reviews = json.loads((folder / "human_review_20261212.json").read_text())["reviews"]
    candidates = json.loads((folder / "manifest.json").read_text())["candidates"]
    by_frame = defaultdict(list)
    for row in candidates:
        review = reviews.get(str(row["id"]), {}).get("review", "")
        if review in {"smoke_non_person", "non_person_unspecified"}:
            by_frame[row["rgb"]].append({**row, "review": review})
    if sum(map(len, by_frame.values())) != 3:
        raise RuntimeError("Expected three archived human-confirmed nonperson regions")
    return by_frame


def replay(output, scope, intervene):
    torch.set_num_threads(2)
    selected, _, threshold = identify_targets()
    low_score = defaultdict(dict)
    for row in selected:
        low_score[row["rgb"]][int(row["target_index"])] = "same_threshold_low_score_33"
    reviewed = archive_review()
    frames = set(low_score) | set(reviewed)
    if scope == "check":
        frames = {selected[0]["rgb"], next(iter(reviewed))}
    elif scope == "test":
        frames = None

    chain = defaultdict(dict)
    for row in read_csv(BASE / "resolution_chain_test_6xgr2gkz/per_target_chain.csv"):
        chain[row["rgb"]][int(row["target_index"])] = row
    archive = load_archives()["A"]
    reference = json.loads((REFERENCE / "manifest.json").read_text())
    fixed = json.loads((R1_FEATURES / "summary.json").read_text())
    test = Path(reference["splits"]["official_test"]["path"])
    hashes = {"R1": sha256(R1), "A": archive.manifest()["weights_sha256"], "test": sha256(test)}
    if hashes != {"R1": fixed["weights_sha256"], "A": reference["weights"]["A"]["weights_sha256"],
                  "test": fixed["split_sha256"]["test"]}:
        raise RuntimeError("Archived weights or test membership changed")
    models = {name: model.eval() for name, model in {
        "R1": attempt_load_one_weight(str(R1), device=torch.device("cpu"), fuse=True)[0],
        "A": archive.model(torch.device("cpu")),
    }.items()}
    validators, loaders, maps = {}, {}, {}
    with ExitStack() as stack, torch.inference_mode():
        for ratio, name in enumerate(MODELS, 1):
            model = models[name]
            if model.fusion_type != "concat" or model.resolution_ratio != ratio or model.stride.tolist() != [4., 8., 16., 32.]:
                raise RuntimeError(f"Unexpected model config: {name}")
            folder = output / name
            folder.mkdir()
            data = {**archive.data, "val": str(test), "resolution_ratio": ratio,
                    "ir_size": [480 // ratio, 640 // ratio]}
            validators[name], loaders[name] = validation_subset(
                replace(archive, data=data), frames, torch.device("cpu"), folder)
            maps[name] = hooks(model, stack)
        scores, spatial, interventions = [], [], []
        for step, batches in enumerate(zip(*loaders.values(), strict=True), 1):
            infos, prepared, filenames = {}, {}, {}
            for name, batch in zip(MODELS, batches, strict=True):
                prepared[name] = validators[name].preprocess(batch)
                infos[name] = validators[name]._prepare_batch(0, prepared[name])
                filenames[name] = batch["im_file"][0]
                if tuple(infos[name]["ori_shape"]) != IMAGE_SIZE or tuple(infos[name]["imgsz"]) != IMAGE_SIZE:
                    raise RuntimeError("Unexpected image geometry")
            rgb = filenames["A"]
            if (filenames["R1"] != rgb or
                    any(not torch.equal(infos["R1"][k], infos["A"][k]) for k in ("bbox", "cls")) or
                    not torch.equal(prepared["R1"]["img"][:, 3:], prepared["A"]["img"][:, 3:])):
                raise RuntimeError("Paired RGB input or annotations differ")
            truth = infos["A"]["bbox"].cpu()
            frame_chain = [chain[rgb].get(i) for i in range(len(truth))]
            if any(row is None for row in frame_chain):
                raise RuntimeError("Missing annotation from archived target chain")
            regions = frame_regions(infos["A"], frame_chain, low_score[rgb], reviewed[rgb])
            if regions:
                boxes = torch.tensor([row["roi"] for row in regions], dtype=torch.float32)
                results = {"selections": [{stage: {} for stage in SCALES} for _ in regions]}
                for name in MODELS:
                    maps[name].clear()
                    raw = models[name](prepared[name]["img"])
                    verify_logits(maps[name], raw)
                    predictions, classes, _ = trace_boxes(raw, infos[name], validators[name], class_id=None)
                    overlaps = box_iou(predictions, boxes)
                    results[name] = {"iou": overlaps, "scores": classes}
                    candidate_trace(maps[name], classes, overlaps, results["selections"], regions, name)
                    for layer, ((h, w), values) in capture_spatial(maps[name], regions, truth).items():
                        for row, measure in zip(regions, values, strict=True):
                            x1, y1, x2, y2 = row["roi"]
                            spatial.append({"rgb": rgb, "model": name, "layer": layer,
                                            **{k: v for k, v in row.items() if k != "roi"}, "height": h, "width": w,
                                            "roi_grid_area": (x2 - x1) * (y2 - y1) * w * h / (640 * 480),
                                            **measure})
                scores.extend({"rgb": rgb, **row} for row in readout_rows(regions, results, maps, models))
                if intervene:
                    interventions.extend({"rgb": rgb, **row} for row in intervention_rows(
                        regions, results, models["A"], prepared["A"]["img"]))
            if step % 100 == 0:
                print(f"Processed {step} paired frames", flush=True)
    write_csv(output / "scale_scores.csv", scores)
    write_csv(output / "layer_spatial.csv", spatial)
    if intervene:
        write_csv(output / "fixed_A_intervention.csv", interventions)
    write_json(output / "summary.json", {"scope": scope, "frames": step, "score_rows": len(scores),
               "spatial_rows": len(spatial), "common_person_threshold": threshold, "sha256": hashes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("check", "cases", "test"), default="check")
    parser.add_argument("--intervene", action="store_true")
    args = parser.parse_args()
    output = Path(mkdtemp(prefix="resolution_full_path_" + args.scope + "_", dir=BASE))
    print(f"Output directory: {output}", flush=True)
    replay(output, args.scope, args.intervene)


if __name__ == "__main__":
    main()
