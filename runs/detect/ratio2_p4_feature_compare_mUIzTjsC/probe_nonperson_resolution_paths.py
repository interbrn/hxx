"""Separate IR input coarsening from native-grid changes on reviewed non-person regions."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from probe_p3_ir_detail import validation_subset
from probe_person_fp_regions import overlap_score, feature_statistics
from trace_ab import load_archives, trace_boxes
from trace_resolution_chain_test import R1, REFERENCE

BASE = Path(__file__).resolve().parent
STAGES = ("p2", "p3", "p4", "p5")
REVIEW_ROOT = BASE / "person_fp_review_kzpkjae1"

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def parameter_digest(model):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def main():
    import torch
    from torch.nn import functional as F
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer-swaps", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu")
    manifest = json.loads((REVIEW_ROOT / "manifest.json").read_text())
    review = json.loads((REVIEW_ROOT / "human_review_20261212.json").read_text())
    cases = [row for row in manifest["candidates"] if row["id"] in (96, 137, 138)]
    if len(cases) != 3 or any(review["reviews"][str(c["id"])]["review"] not in
                             ("non_person_unspecified", "smoke_non_person") for c in cases):
        raise RuntimeError("Require the three reviewed non-person cases")
    frames = {c["rgb"]: c for c in cases}
    archives = load_archives()
    reference = json.loads((REFERENCE / "manifest.json").read_text())
    test = reference["splits"]["official_test"]
    if digest(test["path"]) != test["sha256"]:
        raise RuntimeError("TEST list changed")
    output = Path(mkdtemp(prefix="nonperson_resolution_paths_", dir=REVIEW_ROOT))
    print("OUTPUT", output, flush=True)
    validators, batches = {}, {}
    for group, ratio in (("full", 1), ("low", 2)):
        folder = output / group
        folder.mkdir()
        data = {**archives["A"].data, "val": test["path"],
                "resolution_ratio": ratio, "ir_size": [480 // ratio, 640 // ratio]}
        validators[group], loader = validation_subset(replace(archives["A"], data=data), frames, device, folder)
        batches[group] = {}
        for batch in loader:
            batch = validators[group].preprocess(batch)
            prepared = validators[group]._prepare_batch(0, batch)
            batches[group][batch["im_file"][0]] = (batch["img"], prepared)
    if batches["full"].keys() != batches["low"].keys():
        raise RuntimeError("Input views do not contain the same frames")
    model_a = archives["A"].model(device).eval()
    model_r1, _ = attempt_load_one_weight(str(R1), device=device, fuse=True)
    models = {"A": model_a, "R1": model_r1.eval()}
    initial_hashes = {name: parameter_digest(model) for name, model in models.items()}
    original_ratios = {name: model.resolution_ratio for name, model in models.items()}
    report = {
        "split": "official_test", "device": "cpu", "cases": 3,
        "scope": "Three human-reviewed non-person cases; sample-local inference interventions, not population effects or a retraining experiment.",
        "conditions": {
            "full_grid_full_ir": "Original full-resolution IR, native 1:1 network grid.",
            "full_grid_float_low_ir": "IR float average-pool 2 then nearest restore; native 1:1 grid, reproducing earlier intervention.",
            "full_grid_low_ir": "Actual 2:1 dataset IR raster, nearest restored, native 1:1 grid.",
            "coarse_grid_low_ir": "Exactly the same low IR input tensor, native 2:1 IR grid with normal bilinear same-layer fusion."
        },
        "swaps": "Within a checkpoint, replace only selected aligned IR fusion arguments with cached arguments from the other grid condition; no weights are exchanged.",
        "cutoffs": [manifest["threshold"], manifest["raised_A_threshold"]],
        "region_reference": "Reviewed A candidate box; dynamic-region matching IoU >= 0.5. Also track its exact A raw prediction index across all conditions.",
        "counterfactual_limit": "R1 on 2:1 grids and A on 1:1 grids change the trained inference distribution. Effects identify conditional path dependence, not population training causality.",
        "weights_sha256": {"R1": digest(R1), "A": archives["A"].manifest()["weights_sha256"]},
        "test_sha256": digest(test["path"]), "script_sha256": digest(__file__),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "baselines": [], "interventions": [], "controls": []
    }
    snapshots = {}
    fixed_anchors = {}

    def region_result(raw, case, anchor):
        region = torch.tensor([case["box"]], dtype=torch.float32)
        score, post = overlap_score(raw, case["box"])
        return {
            "same_anchor_person_score": float(raw[1][1, anchor]),
            "same_anchor_fire_score": float(raw[1][0, anchor]),
            "same_anchor_box": raw[0][anchor].tolist(),
            "same_anchor_reference_iou": float(box_iou(raw[0][anchor:anchor+1], region)[0, 0]),
            "region_raw_max_person_score": score, "region_post_person_score": post,
            "region_output_low_cutoff": post is not None and post >= manifest["threshold"],
            "region_output_raised_cutoff": post is not None and post >= manifest["raised_A_threshold"]
        }

    with torch.inference_mode():
        for image, case in frames.items():
            full_input, prepared = batches["full"][image]
            low_input, _ = batches["low"][image]
            if not torch.equal(full_input[:, 3:], low_input[:, 3:]):
                raise RuntimeError("RGB differs between loaders")
            ir_low = F.interpolate(low_input[:, :3], scale_factor=.5, mode="area")
            reconstructed = F.interpolate(ir_low, size=low_input.shape[-2:], mode="nearest")
            if not torch.allclose(reconstructed, low_input[:, :3], atol=1e-7, rtol=0):
                raise RuntimeError("Low IR raster is not an exact nearest-upsampled 2:1 view")
            float_low = full_input.clone()
            float_low[:, :3] = F.interpolate(F.avg_pool2d(full_input[:, :3], 2, 2),
                                             size=full_input.shape[-2:], mode="nearest")
            inputs = {
                "full_grid_full_ir": (full_input, 1),
                "full_grid_float_low_ir": (float_low, 1),
                "full_grid_low_ir": (low_input, 1),
                "coarse_grid_low_ir": (low_input, 2)
            }
            for name in ("A", "R1"):
                model = models[name]
                if model.fusion_type != "concat":
                    raise RuntimeError("Expected the two same-layer concat checkpoints")
                captures = {}
                def capture(stage):
                    def hook(_module, values):
                        rgb, ir = values
                        captures[stage] = {"rgb": rgb.detach().clone(), "ir": ir.detach().clone()}
                    return hook
                cached, raw_results = {}, {}
                with ExitStack() as hooks:
                    for stage in STAGES:
                        hooks.enter_context(model.fusion_convs[stage].register_forward_pre_hook(capture(stage)))
                    # A's production pass first identifies the exact archived raw candidate.
                    order = ("coarse_grid_low_ir", "full_grid_full_ir",
                             "full_grid_float_low_ir", "full_grid_low_ir")
                    for condition in order:
                        tensor, ratio = inputs[condition]
                        model.resolution_ratio = ratio
                        captures.clear()
                        raw = trace_boxes(model(tensor), prepared, validators["full"], class_id=None)
                        raw_results[condition] = raw
                        cached[condition] = {stage: dict(captures[stage]) for stage in STAGES}
                        if name == "A" and condition == "coarse_grid_low_ir":
                            region = torch.tensor([case["box"]], dtype=torch.float32)
                            overlaps = box_iou(raw[0], region).flatten()
                            selected = (overlaps >= .99).nonzero(as_tuple=True)[0]
                            if not len(selected):
                                raise RuntimeError("Production A candidate box not reproduced")
                            errors = (raw[1][1, selected] - case["score"]).abs()
                            anchor = int(selected[errors.argmin()])
                            if float(errors.min()) > .003:
                                raise RuntimeError("Production A score not reproduced")
                            fixed_anchors[case["id"]] = anchor
                    anchor = fixed_anchors[case["id"]]
                    native_post = region_result(raw_results["full_grid_full_ir"], case, anchor)["region_post_person_score"]
                    if name == "R1" and abs(native_post - case["R1_overlapping_post_score"]) > .003:
                        raise RuntimeError("R1 original prediction does not reproduce archive")
                    for condition in order:
                        if any(not torch.equal(cached[condition][stage]["rgb"],
                                               cached["full_grid_full_ir"][stage]["rgb"]) for stage in STAGES):
                            raise RuntimeError("RGB features changed within the fixed checkpoint")
                        row = {"case_id": case["id"], "frame": Path(image).stem, "model": name,
                               "condition": condition, **region_result(raw_results[condition], case, anchor)}
                        row["ir_fusion_shapes"] = {stage: list(cached[condition][stage]["ir"].shape) for stage in STAGES}
                        row["ir_spatial_statistics"] = feature_statistics(
                            {stage: cached[condition][stage]["ir"] for stage in STAGES}, case["box"])
                        report["baselines"].append(row)
                        print("BASE", json.dumps({k: row[k] for k in ("case_id","model","condition","same_anchor_person_score","region_post_person_score","region_output_low_cutoff")}), flush=True)
                    if args.layer_swaps:
                        for target, donor in (("coarse_grid_low_ir", "full_grid_low_ir"),
                                              ("full_grid_low_ir", "coarse_grid_low_ir")):
                            target_input, target_ratio = inputs[target]
                            for stages in [(s,) for s in STAGES] + [STAGES]:
                                def inject(stage):
                                    def hook(_module, values):
                                        rgb, ir = values
                                        replacement = cached[donor][stage]["ir"]
                                        if ir.shape != replacement.shape:
                                            raise RuntimeError("Aligned fusion inputs have different shapes")
                                        return rgb, replacement
                                    return hook
                                model.resolution_ratio = target_ratio
                                with ExitStack() as replacements:
                                    for stage in stages:
                                        replacements.enter_context(model.fusion_convs[stage].register_forward_pre_hook(inject(stage)))
                                    raw = trace_boxes(model(target_input), prepared, validators["full"], class_id=None)
                                row = {"case_id": case["id"], "frame": Path(image).stem, "model": name,
                                       "target": target, "donor": donor, "replaced_stages": list(stages),
                                       **region_result(raw, case, anchor)}
                                report["interventions"].append(row)
                                if stages == STAGES:
                                    max_score_error = float((raw[1] - raw_results[donor][1]).abs().max())
                                    max_box_error = float((raw[0] - raw_results[donor][0]).abs().max())
                                    if max_score_error > 1e-5 or max_box_error > .001:
                                        raise RuntimeError("All-stage replacement failed to reproduce donor output")
                                    report["controls"].append({"case_id": case["id"], "model": name,
                                        "target": target, "all_stages_reproduce_donor": True,
                                        "max_score_error": max_score_error, "max_box_error": max_box_error})
                                print("SWAP", name, case["id"], target, "+".join(stages),
                                      row["same_anchor_person_score"], row["region_post_person_score"], flush=True)
                model.resolution_ratio = original_ratios[name]
            write_json(output / "summary.json", report)
    final_hashes = {name: parameter_digest(model) for name, model in models.items()}
    if initial_hashes != final_hashes:
        raise RuntimeError("Checkpoint parameters or persistent state changed")
    report["parameter_state_unchanged"] = True
    report["rgb_input_and_features_unchanged"] = True
    report["all_stage_control_count"] = len(report["controls"])
    write_json(output / "summary.json", report)
    print("COMPLETED", output / "summary.json", flush=True)

if __name__ == "__main__":
    main()
