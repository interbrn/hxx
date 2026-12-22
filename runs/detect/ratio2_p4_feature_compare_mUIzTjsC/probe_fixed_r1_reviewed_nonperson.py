"""Bounded fixed-R1 IR input coarsening on three user-reviewed non-person regions."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from probe_p3_ir_detail import validation_subset
from probe_person_fp_regions import overlap_score
from trace_ab import load_archives, trace_boxes
from trace_resolution_chain_test import R1, REFERENCE

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    import torch
    from torch.nn import functional as F
    from ultralytics.nn.tasks import attempt_load_one_weight
    from ultralytics.utils.metrics import box_iou

    torch.set_num_threads(2)
    device = torch.device("cpu")
    review_root = BASE / "person_fp_review_kzpkjae1"
    source = json.loads((review_root / "manifest.json").read_text())
    review_path = review_root / "human_review_20261212.json"
    review = json.loads(review_path.read_text())
    ids = (96, 137, 138)
    all_cases = {row["id"]: row for row in source["candidates"]}
    cases = [all_cases[cid] for cid in ids]
    for cid in ids:
        if review["reviews"][str(cid)]["review"] not in ("non_person_unspecified", "smoke_non_person"):
            raise RuntimeError("Region is not reviewed as non-person")
    out = Path(mkdtemp(prefix="fixed_r1_reviewed_nonperson_", dir=review_root))
    print("OUTPUT", out, flush=True)
    reference = json.loads((REFERENCE / "manifest.json").read_text())
    chain = json.loads((BASE / "resolution_chain_test_6xgr2gkz/manifest.json").read_text())
    if digest(R1) != chain["R1_weights_sha256"]:
        raise RuntimeError("R1 checkpoint hash mismatch")
    test = reference["splits"]["official_test"]
    if digest(test["path"]) != test["sha256"]:
        raise RuntimeError("TEST list hash mismatch")
    archives = load_archives()
    data = {**archives["A"].data, "val": test["path"], "resolution_ratio": 1, "ir_size": [480, 640]}
    folder = out / "data"
    folder.mkdir()
    frames = {row["rgb"]: [row] for row in cases}
    validator, loader = validation_subset(replace(archives["A"], data=data), frames, device, folder)
    model, _ = attempt_load_one_weight(str(R1), device=device, fuse=True)
    model.eval()
    if model.resolution_ratio != 1 or model.fusion_type != "concat":
        raise RuntimeError("Expected frozen R1 same-layer network")
    cutoff = source["threshold"]
    rows = []
    with torch.inference_mode():
        for batch in loader:
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            image = batch["im_file"][0]
            case = frames[image][0]
            native_input = batch["img"]
            reduced_input = native_input.clone()
            reduced_input[:, :3] = F.interpolate(
                F.avg_pool2d(native_input[:, :3], 2, 2),
                size=native_input.shape[-2:], mode="nearest")
            if not torch.equal(native_input[:, 3:], reduced_input[:, 3:]):
                raise RuntimeError("RGB changed")
            original = trace_boxes(model(native_input), prepared, validator, class_id=None)
            changed = trace_boxes(model(reduced_input), prepared, validator, class_id=None)
            region = torch.tensor([case["box"]], dtype=torch.float32)
            overlap = box_iou(original[0], region).flatten()
            eligible = (overlap >= .5).nonzero(as_tuple=True)[0]
            if not len(eligible):
                raise RuntimeError("Original R1 has no raw box matching the reviewed region")
            anchor = int(eligible[original[1][1, eligible].argmax()])
            native_max, native_post = overlap_score(original, case["box"])
            reduced_max, reduced_post = overlap_score(changed, case["box"])
            archived = case["R1_overlapping_post_score"]
            if archived is not None and (native_post is None or abs(native_post - archived) > .003):
                raise RuntimeError("Original R1 prediction replay disagrees with archive")
            row = {
                "case_id": case["id"], "rgb": image,
                "human_review": review["reviews"][str(case["id"])],
                "A_reference_box": case["box"], "A_reference_score": case["score"],
                "R1_archived_post_score": archived,
                "native_same_anchor_person_score": float(original[1][1, anchor]),
                "reduced_same_anchor_person_score": float(changed[1][1, anchor]),
                "native_same_anchor_reference_iou": float(overlap[anchor]),
                "reduced_same_anchor_reference_iou": float(box_iou(changed[0][anchor:anchor+1], region)[0, 0]),
                "native_region_raw_max_person_score": native_max,
                "reduced_region_raw_max_person_score": reduced_max,
                "native_region_post_person_score": native_post,
                "reduced_region_post_person_score": reduced_post,
                "native_region_output_at_fixed_cutoff": native_post is not None and native_post >= cutoff,
                "reduced_region_output_at_fixed_cutoff": reduced_post is not None and reduced_post >= cutoff
            }
            rows.append(row)
            print("CASE", json.dumps(row, ensure_ascii=False), flush=True)
    if len(rows) != len(cases):
        raise RuntimeError("Incomplete replay")
    report = {
        "split": "official_test", "device": "cpu", "cases": len(rows),
        "scope": "Three user-reviewed, non-person examples selected from A candidates; not a population estimate.",
        "intervention": "Fixed R1 weights and 1:1 network grid; IR-only float avg_pool2d(2) then nearest restore. RGB unchanged.",
        "cutoff": cutoff,
        "region_match_iou": .5, "postprocess_conf": .001, "nms_iou": .7,
        "weights_sha256": digest(R1),
        "test_sha256": digest(test["path"]),
        "human_review_sha256": digest(review_path),
        "script_sha256": digest(__file__),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "rows": rows
    }
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("COMPLETED", out / "summary.json", flush=True)

if __name__ == "__main__":
    main()
