"""Launch one opt-in Protocol A multiscale fusion comparison from the archived B run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import mkdtemp

import torch
import yaml

from tools.experiment_registry import EXPERIMENT_REGISTRY
from tools.ratio2_ab_diagnostics import PROJECT_ROOT, PROJECTION_KEY, load_data, shared_init_digest, write_json
from tools.run_ratio2_ab import snapshot_data
from ultralytics.nn.tasks import DualStreamDetectionModel


EXPERIMENTS = {
    "J": "ratio2_cross_layer_p345",
    "K": "ratio2_cross_layer_p34",
    "L": "ratio2_cross_layer_p35",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reference(reference):
    """Check B's archived recipe, file digests and Protocol A lists."""
    archive = json.loads((reference / "comparison_manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((reference / "B/experiment_manifest.json").read_text(encoding="utf-8"))
    if archive["groups"].get("B") != "ratio2_cross_layer_concat" or manifest["experiment"] != archive["groups"]["B"]:
        raise ValueError("The reference must be a B (cross-layer concat) run.")
    if not (reference / "B/internal_val/internal_val_metrics.json").is_file():
        raise ValueError("B must have completed independent internal validation.")

    training = manifest["training"]
    if training["augmentation"] != "protocol-a" or not training["no_aux"] or not training["cos_lr"]:
        raise ValueError("Use a Protocol A B run with no auxiliary loss and cosine scheduling.")
    args = yaml.safe_load((reference / "B/args.yaml").read_text(encoding="utf-8"))
    if (args["box"], args["dfl"]) != (7.5, 1.5):
        raise ValueError("J/K/L require the B loss weights box=7.5 and dfl=1.5.")

    data = load_data(reference / "B_data.yaml", Path(manifest["data_root"]).resolve(strict=True))
    init_path = reference / "shared_initialization.pt"
    for field, file in (
        ("initialization_file_sha256", init_path),
        ("coco_weights_sha256", training["pretrained"]),
        ("train_list_sha256", data["train"]),
        ("val_list_sha256", data["val"]),
    ):
        if sha256(file) != archive[field]:
            raise ValueError(f"The archived B digest does not match {file}: {field}")

    initial = torch.load(init_path, map_location="cpu", weights_only=True)
    return archive, training, data, initial


def initialize_candidate(experiment, initial, seed):
    """Copy all surviving B tensors and keep the new per-stage projections."""
    model_file = PROJECT_ROOT / EXPERIMENT_REGISTRY[experiment]["model"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = DualStreamDetectionModel(str(model_file), ch=6, nc=2, verbose=False)

    baseline = {**initial["shared"], PROJECTION_KEY: initial["projection"]}
    candidate = model.state_dict()
    new_weights = {
        f"fusion_convs.{stage}.ir_project.weight" for stage in model.yaml["cross_layer_stages"] if stage != "p3"
    }
    if candidate.keys() - baseline.keys() != new_weights:
        raise ValueError("J/K/L must add only the specified P4/P5 projection weights.")
    removed = baseline.keys() - candidate.keys()
    if any(
        not name.startswith("backbone_ir.") or int(name.split(".")[1]) < len(model.backbone_ir)
        for name in removed
    ):
        raise ValueError("J/K/L may only remove unused tail layers from the B infrared backbone.")
    inherited = {name: baseline[name] for name in candidate if name in baseline}
    model.load_state_dict({**candidate, **inherited}, strict=True)
    return model


def training_environment(gpu_uuid):
    """Check the requested CUDA mask in a fresh process before preparing a run."""
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_uuid or ""):
        raise ValueError("正式训练需要 --gpu-uuid 指定完整的 GPU UUID。")

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid}
    probe = subprocess.run(
        [
            sys.executable, "-c",
            "import torch; "
            "raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        message = f"指定 GPU {gpu_uuid} 不能作为唯一可用的 CUDA 设备，训练未启动。"
        if probe.stderr.strip():
            message += "\n" + probe.stderr.strip()
        raise ValueError(message)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=EXPERIMENTS)
    parser.add_argument("--reference-run", required=True, type=Path, help="Completed B or A/B run directory.")
    parser.add_argument("--gpu-uuid", help="Physical GPU UUID for training.")
    parser.add_argument("--dry-run", action="store_true", help="Check the reference and resolve arguments on CPU.")
    args = parser.parse_args()
    env = None
    if not args.dry_run:
        try:
            env = training_environment(args.gpu_uuid)
        except ValueError as exc:
            parser.error(str(exc))

    reference = args.reference_run.resolve(strict=True)
    archive, training, data, initial = load_reference(reference)
    group = args.group
    experiment = EXPERIMENTS[group]
    model = initialize_candidate(experiment, initial, training["seed"])

    command = [
        sys.executable, "-u", "train.py", "--profile", "server_full", "--experiment", experiment,
        "--name", group, "--data-root", data["path"], "--coco-weights", training["pretrained"],
        "--imgsz", *map(str, training["imgsz"]), "--no-test-after-train",
    ]
    for key in (
        "epochs", "batch", "nbs", "workers", "seed", "cls", "optimizer", "lr0", "lrf",
        "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
    ):
        command.extend(("--" + key.replace("_", "-"), str(training[key])))
    if training["deterministic"]:
        command.append("--deterministic")
    if training["no_amp"]:
        command.append("--no-amp")
    if args.dry_run:
        command.extend(("--data", str(reference / "B_data.yaml"), "--device", "cpu", "--dry-run"))
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        return

    parent = PROJECT_ROOT / "runs" / "detect"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"ratio2_{group.lower()}_", dir=parent))
    config = snapshot_data(data, output, group)
    init_path = output / "shared_initialization.pt"
    state = model.state_dict()
    projection = state.pop(PROJECTION_KEY)
    torch.save({"shared": state, "projection": projection}, init_path)
    digest = shared_init_digest(model)
    write_json(output / "comparison_manifest.json", {
        "groups": {group: experiment},
        "reference_run": str(reference),
        "native_cross_layer_stages": model.yaml["cross_layer_stages"],
        "ir_backbone_layers": len(model.backbone_ir),
        "gpu_uuid": args.gpu_uuid,
        "epochs": training["epochs"],
        "batch": training["batch"],
        "seed": training["seed"],
        "box": 7.5,
        "dfl": 1.5,
        "coco_weights_sha256": archive["coco_weights_sha256"],
        "train_list_sha256": archive["train_list_sha256"],
        "val_list_sha256": archive["val_list_sha256"],
        "initialization_file_sha256": sha256(init_path),
        "shared_init_sha256": digest,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=PROJECT_ROOT, text=True),
        "evaluation_split": "internal_val",
    })

    command.extend((
        "--data", str(config), "--project", str(output), "--device", "",
        "--shared-init-weights", str(init_path), "--shared-init-sha256", digest,
    ))
    print(f"{group} run directory: {output}", flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
