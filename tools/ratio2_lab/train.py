"""Protocol A training with either archived starting tensors or an explicit warm start."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
import yaml

from tools.ratio2_ab_diagnostics import PROJECTION_KEY, shared_init_digest, write_json
from tools.ratio2_lab.archive import load_detector, make_run, read_split, save_receipt
from tools.ratio2_lab.model import LabDetector
from tools.run_ratio2_extensions import sha256
from ultralytics.data import build as data_build
from ultralytics.models.yolo.detect.train import ProtocolADetectionTrainer
from ultralytics.utils import yaml_load


RECIPE = (
    "epochs", "batch", "nbs", "workers", "seed", "deterministic", "optimizer", "lr0", "lrf",
    "momentum", "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
    "cls", "dfl", "cos_lr", "amp", "val_period", "close_mosaic", "patience", "save_best",
    "save_period", "mosaic", "mixup", "copy_paste", "degrees", "translate", "scale",
    "shear", "perspective", "flipud", "fliplr", "hsv_h", "hsv_s", "hsv_v", "rect", "multi_scale",
)


def baseline_state(archive, weights=None):
    if weights is not None:
        model = load_detector(weights, "cpu", fuse=False)
        return model.state_dict()
    if not archive.initialization_sha256:
        raise ValueError(f"No archived starting weights for {archive.group}; use an explicit warm start.")
    payload = torch.load(archive.initialization, map_location="cpu", weights_only=True)
    state = dict(payload["shared"])
    projection = payload.get("projection")
    if projection is not None and archive.group != "A":
        state[PROJECTION_KEY] = projection
    return state


def build_candidate(exp, archive, weights=None):
    cfg = deepcopy(yaml_load(str(archive.config)))
    cfg["resolution_ratio"] = exp.changes.get("ratio", archive.data["resolution_ratio"])
    cfg["ratio2_lab"] = deepcopy(exp.changes)
    source = baseline_state(archive, weights)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(archive.training["seed"])
        model = LabDetector(cfg, ch=6, nc=2, verbose=False)
    missing, unexpected = model.load_state_dict(source, strict=False)
    if unexpected or any(not key.startswith("lab_") for key in missing):
        raise ValueError(f"Shared model tensor mismatch: missing={missing}, unexpected={unexpected}")
    loaded = model.state_dict()
    for key, tensor in source.items():
        if key not in loaded or not torch.equal(loaded[key], tensor.to(loaded[key].dtype)):
            raise ValueError(f"Shared tensor was not copied exactly: {key}")
    model.names = {0: "fire", 1: "person"}
    return cfg, model


def archived_recipe(exp, archive, args):
    old = yaml_load(str(archive.train_record.parent / "args.yaml"))
    if archive.training["augmentation"] != "protocol-a" or old["imgsz"] != [480, 640]:
        raise ValueError("Expected the archived Protocol A 480x640 recipe.")
    recipe = {k: old[k] for k in RECIPE if k in old}
    recipe.update(
        box=exp.changes.get("box", old["box"]),
        epochs=old["epochs"] if args.epochs is None else args.epochs,
        batch=old["batch"] if args.batch is None else args.batch,
        imgsz=[480, 640], pretrained=False, resume=False, task="detect",
    )
    return recipe


def fit(exp, archive, args, device):
    weights = Path(args.weights or archive.weights).resolve(strict=True) if args.init_from_best else None
    model_cfg, model = build_candidate(exp, archive, weights)
    recipe = archived_recipe(exp, archive, args)
    init = "best_checkpoint_warm_start" if weights is not None else "archived_common_start"
    digest = shared_init_digest(model, include_projection=True)
    if args.dry_run:
        print({"group": exp.name, "reference": exp.reference, "initialization": init,
               "shared_digest": digest, "box": recipe["box"], "epochs": recipe["epochs"]})
        return None

    cv2.setNumThreads(0)
    data_build.PIN_MEMORY = device.type == "cuda"
    output = make_run(exp.name, "train", args.output_root)
    data = archive.evaluation_data("val", output, ratio=model.resolution_ratio)
    if set(read_split(data["train"])) & set(read_split(data["val"])):
        raise ValueError("Training and internal validation lists overlap.")
    data_yaml = output / "data.yaml"
    for split in ("train", "val"):
        copied = output / f"{split}.txt"
        copied.write_bytes(Path(data[split]).read_bytes())
        data[split] = str(copied)
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    model_yaml = output / "model.yaml"
    model_yaml.write_text(yaml.safe_dump(model_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    save_receipt(
        output, exp, archive, phase="train", initialization=init, start_tensor_sha256=digest, recipe=recipe,
        warm_start_path=str(weights) if weights is not None else None,
        warm_start_sha256=sha256(weights) if weights is not None else None,
        gpu_uuid=args.gpu_uuid, data_config=str(data_yaml),
    )

    trainer = ProtocolADetectionTrainer(overrides={
        **recipe, "model": str(model_yaml), "data": str(data_yaml), "project": str(output),
        "name": exp.name, "device": "" if device.type == "cuda" else "cpu", "plots": False,
    })
    trainer.model = model

    def verify_initialization(current):
        actual = shared_init_digest(current.model, include_projection=True)
        if actual != digest:
            raise RuntimeError("Training model differs from the prepared initialization.")
        write_json(output / "shared_initialization.json", {"expected": digest, "actual": actual})

    trainer.add_callback("on_pretrain_routine_end", verify_initialization)
    trainer.train()
    best = Path(trainer.best).resolve(strict=True)
    print(f"Best: {best}", flush=True)
    return best
