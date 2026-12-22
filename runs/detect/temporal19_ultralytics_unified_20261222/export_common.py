"""Prepare existing old/new predictions on the verified common TEST subset."""

import json
from pathlib import Path


ROOT = Path("/home/huangxinxin/undergraduate-github/runs/detect")
OLD = ROOT / "ratio2_p4_feature_compare_mUIzTjsC"
BASE = ROOT / "temporal19_20261215_223002_WyTgo4x7/coco_reval"
CROSS6 = ROOT / "temporal19_cross6_20261218/coco_reval"
CROSS3 = ROOT / "temporal19_cross3_fixed_20261219/coco_reval"
PAIRS = {
    "same": (OLD / "ab_cocoeval_val_test_h4twpktl/official_test", "A", BASE / "temporal_feature_up"),
    "P2": (OLD / "cross_layout_coco_l6puv3dr/A_P2cross", "A_P2cross", CROSS3 / "two_fixed"),
    "P3": (OLD / "ab_cocoeval_val_test_h4twpktl/official_test", "B", CROSS6 / "three"),
    "P4": (OLD / "cross_layout_coco_l6puv3dr/A_P4cross", "A_P4cross", ROOT / "temporal19_cross_p4_20261220/coco_reval/four"),
    "P2_P3": (OLD / "cross_layout_multi_coco_cjmlr2if/B_P2cross", "B_P2cross", CROSS6 / "two_three"),
    "P2_P4": (OLD / "cross_layout_coco_l6puv3dr/P2P4_cross", "P2P4_cross", CROSS3 / "two_four_fixed"),
    "P2_P5": (OLD / "cross_layout_multi_coco_cjmlr2if/P2P5_cross", "P2P5_cross", CROSS3 / "two_five_fixed"),
    "P3_P4": (OLD / "cross_layout_multi_coco_cjmlr2if/K", "K", ROOT / "temporal19_cross_p34_20261220/coco_reval/three_four"),
    "P2_P3_P4": (OLD / "cross_layout_multi_coco_oconh0ab/K_P2cross", "K_P2cross", CROSS6 / "two_three_four"),
    "P2_P3_P5": (OLD / "cross_layout_multi_coco_gc7u18s4/L_P2cross", "L_P2cross", CROSS6 / "two_three_five"),
    "all_cross": (OLD / "cross_layout_multi_coco_mhau59wx/J_P2cross", "J_P2cross", BASE / "temporal_cross_all"),
}
OUT = ROOT / "temporal19_old_new_common_test_20261221/ultralytics_cache"
OUT.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


common = set((OUT.parent / "summary/common_test_frames.txt").read_text().splitlines())
assert len(common) == 517
reference = read(BASE / "temporal_feature_up/ground_truth.json")
reference_names = {image["id"]: Path(image["file_name"]).stem for image in reference["images"]}
truth = {
    "images": [{**image, "id": reference_names[image["id"]]} for image in reference["images"] if reference_names[image["id"]] in common],
    "annotations": [{**annotation, "image_id": reference_names[annotation["image_id"]]} for annotation in reference["annotations"] if reference_names[annotation["image_id"]] in common],
    "categories": reference["categories"],
}
assert len(truth["images"]) == 517 and len(truth["annotations"]) == 822
(OUT / "ground_truth.json").write_text(json.dumps(truth), encoding="utf-8")
manifest = []
for layout, (old_folder, old_group, new_folder) in PAIRS.items():
    old_gt_path = old_folder / "ground_truth.json"
    if not old_gt_path.exists():
        old_gt_path = old_folder.parent / "ground_truth.json"
    for protocol, pred_path, gt_path in (
        ("old", old_folder / f"{old_group}_predictions.json", old_gt_path),
        ("new", new_folder / "predictions.json", new_folder / "ground_truth.json"),
    ):
        ground = read(gt_path)
        names = {image["id"]: Path(image["file_name"]).stem for image in ground["images"]}
        predictions = [{**row, "image_id": names[row["image_id"]]} for row in read(pred_path) if names[row["image_id"]] in common]
        path = OUT / f"{protocol}_{layout}_pred.json"
        path.write_text(json.dumps(predictions), encoding="utf-8")
        manifest.append({"protocol": protocol, "layout": layout, "source_prediction": str(pred_path), "exported_prediction": str(path)})
(OUT / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"EXPORTED {len(manifest)} common-subset conditions")
