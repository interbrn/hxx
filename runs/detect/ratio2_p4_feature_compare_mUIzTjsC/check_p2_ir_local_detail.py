"""Test whether previously restored people depend on the native IR P1 grid at fusion."""
from collections import defaultdict, Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

from compare_a_person_p2 import read_csv, spatial_metrics
from evaluate_ab_cocoeval import write_json
from evaluate_cross_layouts import detector_archives, read_json
from probe_p3_ir_detail import validation_subset
from run import write_csv
from trace_ab import BASE, IMAGE_SIZE, associate, trace_boxes

REFERENCE = BASE / "cross_layout_coco_l6puv3dr"


def cohort():
    targeted = [row for row in read_csv(REFERENCE / "low_score_33_layouts.csv") if row["layout"] == "A_P2cross"]
    stable = [row for row in read_csv(REFERENCE / "per_target_layouts.csv")
              if row["layout"] == "A_P2cross" and row["class"] == "person"
              and row["R1_hit"] == row["A_hit"] == row["layout_hit"] == "True"]
    selected = []
    used = set()
    for row in targeted:
        selected.append({**row, "case_group": "recovered_14" if row["recovered"] == "True" else "still_missed_19"})
        options = [item for item in stable if item["rgb"] != row["rgb"]
                   and (item["rgb"], item["target_index"]) not in used]
        pick = min(options, key=lambda item: (item["video"] != row["video"],
                   abs(float(item["short_edge_px"])-float(row["short_edge_px"])),
                   item["rgb"], int(item["target_index"])))
        used.add((pick["rgb"], pick["target_index"]))
        selected.append({**pick, "case_group": "stable_33"})
    if Counter(r["case_group"] for r in selected) != {"recovered_14":14, "still_missed_19":19, "stable_33":33}:
        raise RuntimeError("Did not recreate target and comparison cohorts")
    return selected


def summarize(rows):
    output = {}
    for condition in ("coarse",):
        for cohort_name in ("recovered_14","still_missed_19","stable_33","recovered_video2"):
            sample = [r for r in rows if (r["case_group"] == cohort_name or
                     (cohort_name == "recovered_video2" and r["case_group"] == "recovered_14" and r["video"] == "video2"))]
            result = {"targets": len(sample),
                      "native_hits": sum(r["native_match"] for r in sample),
                      f"{condition}_hits": sum(r[f"{condition}_match"] for r in sample)}
            for field in ("anchor_score","anchor_iou","ir_contrast","fused_contrast","ir_radius","fused_radius"):
                changes = [r[f"{condition}_{field}"]-r[f"native_{field}"] for r in sample
                           if r[f"{condition}_{field}"] is not None and r[f"native_{field}"] is not None]
                result[field] = {"median_delta":median(changes), "decreased":sum(v<0 for v in changes),
                                 "increased":sum(v>0 for v in changes), "count":len(changes)}
            output[cohort_name] = result
    return output


def run(output):
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.metrics import box_iou

    device = torch.device("cpu")
    torch.set_num_threads(2)
    frames = defaultdict(list)
    for row in cohort():
        frames[row["rgb"]].append(row)
    source = read_json(REFERENCE / "layout_diagnosis.json")
    cutoff = source["working_points"]["person"]["A_P2cross"]["confidence"]
    archive = detector_archives()["A_P2cross"]
    test = read_json(BASE / "ab_cocoeval_val_test_h4twpktl/manifest.json")["splits"]["official_test"]["path"]
    model = archive.model(device).eval()
    p2 = model.fusion_convs["p2"]
    if p2.ir_stage != "p1":
        raise RuntimeError("Expected native IR P1 at the RGB P2 fusion entrance")
    validator, loader = validation_subset(replace(archive, data={**archive.data, "val":test}), frames, device, output)
    captured = {}
    mode = "native"

    def replace_ir(_module, inputs):
        rgb, ir = inputs
        if tuple(ir.shape[-2:]) != (120,160) or tuple(rgb.shape[-2:]) != (120,160):
            raise RuntimeError("P2 and native IR P1 must both be 120x160")
        if mode == "coarse":
            ir = F.interpolate(F.avg_pool2d(ir, kernel_size=2, stride=2),
                               size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        captured["ir"] = ir
        return rgb, ir

    def save_fused(_module, _inputs, out):
        captured["fused"] = out

    records = []
    with p2.register_forward_pre_hook(replace_ir), p2.register_forward_hook(save_fused), torch.inference_mode():
        for batch in loader:
            batch = validator.preprocess(batch)
            prepared = validator._prepare_batch(0, batch)
            if tuple(prepared["imgsz"]) != IMAGE_SIZE or tuple(prepared["ori_shape"]) != IMAGE_SIZE:
                raise RuntimeError("Image geometry changed")
            image = batch["im_file"][0]
            truth, classes = prepared["bbox"].cpu(), prepared["cls"].cpu()
            target_rows = frames[image]
            indices = [int(row["target_index"]) for row in target_rows]
            assert all(int(classes[i]) == 1 for i in indices)
            regions = truth[indices]
            stats = {}
            for mode in ("native", "coarse"):
                captured.clear()
                boxes, scores, post = trace_boxes(model(batch["img"]), prepared, validator, class_id=None)
                if captured.keys() != {"ir","fused"}:
                    raise RuntimeError("Fusion hooks did not fire")
                raw_iou = box_iou(boxes, regions)
                hits = {index:(score, iou) for label,score,index,iou in
                        associate(post, truth, classes, range(len(truth))) if label == "person" and index is not None}
                metrics = {name:spatial_metrics(value[0], regions.tolist(), truth.tolist())
                           for name,value in captured.items()}
                stats[mode] = (scores[1], raw_iou, hits, metrics)
            for local, row in enumerate(target_rows):
                index = indices[local]
                scores, raw_iou, _, _ = stats["native"]
                qualified = raw_iou[:,local] >= .5
                anchor = int(scores.masked_fill(~qualified, -1).argmax()) if qualified.any() else int(raw_iou[:,local].argmax())
                entry = {"rgb":image, "target_index":index, "video":row["video"], "case_group":row["case_group"],
                         "native_best_anchor":anchor, "short_edge_px":float(row["short_edge_px"])}
                for condition, (scores, ious, hits, metrics) in stats.items():
                    entry[f"{condition}_anchor_score"] = float(scores[anchor])
                    entry[f"{condition}_anchor_iou"] = float(ious[anchor,local])
                    score, iou = hits.get(index, (None,None))
                    entry[f"{condition}_match_score"] = score
                    entry[f"{condition}_match_iou"] = iou
                    entry[f"{condition}_match"] = score is not None and score >= cutoff
                    for stage in ("ir","fused"):
                        for field in ("contrast","radius"):
                            entry[f"{condition}_{stage}_{field}"] = metrics[stage][local][field]
                expected = row["case_group"] != "still_missed_19"
                if entry["native_match"] != expected:
                    raise RuntimeError(f"Native replay did not reproduce the archived match at {image} target {index}")
                records.append(entry)
    if len(records) != 66:
        raise RuntimeError("Incomplete selected-cohort replay")
    write_csv(output / "p2_ir_coarsening_cases.csv", records)
    result = {"frames":len(frames), "targets":len(records), "threshold":cutoff,
              "intervention":"Average-pool only the native IR P1 tensor entering RGB P2 from 120x160 to 60x80 (HxW), then bilinear resize back",
              "weights":archive.manifest(), "primary_cohort":"33 low-score A cases from the archived TEST, 14 restored by A_P2cross",
              "control":"33 common-hit targets selected without replacement by video then nearest short edge",
              "groups":summarize(records)}
    write_json(output / "p2_ir_coarsening.json", result)
    print(f"Completed: {output / 'p2_ir_coarsening.json'}", flush=True)


if __name__ == "__main__":
    from tools.ratio2_complement_runtime import configure_cuda_visibility
    configure_cuda_visibility(None, False, cpu=True)
    output = Path(mkdtemp(prefix="p2_ir_local_detail_", dir=BASE))
    print(f"Output: {output}", flush=True)
    run(output)
