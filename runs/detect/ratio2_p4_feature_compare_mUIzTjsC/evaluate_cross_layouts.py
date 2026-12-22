"""Score the archived single-stage cross-resolution layouts on the same COCO TEST."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import json
import subprocess

from evaluate_ab_cocoeval import evaluate_split, write_json
from trace_resolution_chain_test import REFERENCE
from trace_ab import BASE, ROOT, load_archives
from tools.ratio2_complement_runtime import (
    EVAL_CONF, EVAL_IOU, MAX_DET, check_cuda_visibility, configure_cuda_visibility,
)

HISTORY = ROOT / "runs/detect/protocol_a_test38_ki078tab"
LAYOUTS = {
    "A_P2cross": (("p2",), "ratio2_cross_layer_p2"),
    "A_P4cross": (("p4",), "ratio2_cross_layer_p4"),
    "A_P5cross": (("p5",), "ratio2_cross_layer_p5"),
    "P2P4_cross": (("p2", "p4"), "ratio2_cross_layer_p24"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def detector_archives():
    from tools.ratio2_ab_diagnostics import load_data
    from tools.run_ratio2_complements import ArchivedDetector
    from tools.run_ratio2_extensions import sha256, verify_data_contract

    baseline = load_archives()
    batch = read_json(HISTORY / "run_manifest.json")["weights"]
    for name, (_, experiment) in LAYOUTS.items():
        archive = read_json(HISTORY / name / "run_manifest.json")["detector"]
        source = batch[name]
        weights = Path(archive["weights"]).resolve(strict=True)
        config = Path(archive["config"]).resolve(strict=True)
        training = read_json(Path(source["training_manifest"]))
        if Path(source["path"]).resolve() != weights:
            raise RuntimeError(f"{name}: evaluation and batch weights point to different files")
        if not (sha256(weights) == source["sha256"] == archive["weights_sha256"]):
            raise RuntimeError(f"{name}: weight hash changed")
        if training["experiment"] != experiment:
            raise RuntimeError(f"{name}: unexpected training experiment {training['experiment']}")
        data = load_data(config, Path(training["data_root"]).resolve(strict=True))
        verify_data_contract(data, training["resolved_data"])
        hashes = {split: sha256(data[split]) for split in ("train", "val")}
        if hashes != archive["split_sha256"]:
            raise RuntimeError(f"{name}: archived TRAIN/VAL list hashes changed")
        detector = ArchivedDetector(config, data, weights, hashes)
        baseline["A"].compatible_with(detector)
        baseline[name] = detector
    return baseline


def verify_routing(name, model):
    expected, _ = LAYOUTS[name]
    actual = tuple(stage for stage in ("p2", "p3", "p4", "p5")
                   if getattr(model.fusion_convs[stage], "ir_stage", stage) != stage)
    if expected != actual:
        raise RuntimeError(f"{name}: expected {expected}, got {actual}")


def run(output, uuid, check):
    import torch
    from tools.run_ratio2_extensions import sha256

    torch.set_num_threads(2)
    if uuid:
        check_cuda_visibility(uuid, torch.cuda.device_count())
    device = torch.device("cuda:0" if uuid else "cpu")
    archives = detector_archives()
    source = read_json(REFERENCE / "manifest.json")
    test = Path(source["splits"]["official_test"]["path"])
    if sha256(test) != source["splits"]["official_test"]["sha256"]:
        raise RuntimeError("Official TEST list changed")
    if source["nms"] != {"conf": EVAL_CONF, "iou": EVAL_IOU, "max_det": MAX_DET} or source["coco_max_det"] != 100:
        raise RuntimeError("Protocol differs from the archived A/B COCO evaluation")
    gt = read_json(REFERENCE / "official_test/ground_truth.json")
    write_json(output / "manifest.json", {
        "reference": str(REFERENCE), "script_sha256": sha256(Path(__file__)),
        "test_sha256": sha256(test), "nms": source["nms"],
        "coco_max_det": source["coco_max_det"], "evaluator": "COCOeval",
        "smoke_test": check, "gpu_uuid": uuid,
        "checkpoints": {name: archives[name].manifest() for name in LAYOUTS},
    })
    result = {}
    for name in LAYOUTS:
        detector = archives[name]
        model = detector.model(device).eval()
        verify_routing(name, model)
        folder = output / name
        folder.mkdir()
        scores = evaluate_split(folder, "official_test", test, detector.data,
                                {name: model}, device, check, groups=(name,))
        if not check and read_json(folder / "ground_truth.json") != gt:
            raise RuntimeError(f"{name}: TEST images, ground truth or annotation order changed")
        result[name] = scores[name]["groups"]
        print(f"{name}: {json.dumps(result[name])}", flush=True)
        del model
    write_json(output / "cocoeval.json", result)
    print(f"COCOeval completed: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(4))
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.allow_shared_gpu and args.gpu is None:
        parser.error("--allow-shared-gpu requires --gpu")
    uuid = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"], text=True,
    ).strip() if args.gpu is not None else None
    configure_cuda_visibility(uuid, args.allow_shared_gpu, cpu=uuid is None)
    if args.check:
        with TemporaryDirectory(prefix="cross_layout_check_") as folder:
            run(Path(folder), uuid, True)
    else:
        output = Path(mkdtemp(prefix="cross_layout_coco_", dir=BASE))
        print(f"Output directory: {output}", flush=True)
        run(output, uuid, False)


if __name__ == "__main__":
    main()
