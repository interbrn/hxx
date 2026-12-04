"""Run the opt-in Protocol A I group from an archived B initialization and recipe."""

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

from tools.experiment_registry import EXPERIMENT_REGISTRY
from tools.ratio2_ab_diagnostics import PROJECT_ROOT, PROJECTION_KEY, load_data, shared_init_digest
from tools.run_ratio2_ab import snapshot_data
from ultralytics.nn.tasks import DualStreamDetectionModel


EXPERIMENT = "ratio2_cross_layer_ir_spatial_gate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-run", required=True, type=Path, help="Completed B or A/B run directory.")
    parser.add_argument("--gpu-uuid", help="Physical GPU UUID to use for a training run.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.gpu_uuid or ""):
        parser.error("A training run requires --gpu-uuid GPU-...")

    reference = args.reference_run.resolve(strict=True)
    archive = json.loads((reference / "comparison_manifest.json").read_text(encoding="utf-8"))
    manifest = json.loads((reference / "B/experiment_manifest.json").read_text(encoding="utf-8"))
    if "B" not in archive["groups"] or manifest["experiment"] != "ratio2_cross_layer_concat":
        raise ValueError("The reference must contain a completed B experiment.")
    if not (reference / "B/internal_val/internal_val_metrics.json").is_file():
        raise ValueError("B must have completed internal validation.")
    training = manifest["training"]
    if training["augmentation"] != "protocol-a" or not training["no_aux"] or not training["cos_lr"]:
        raise ValueError("The B recipe must use protocol-a augmentation, no auxiliary loss and cosine scheduling.")
    data_root = Path(manifest["data_root"]).resolve(strict=True)
    data_config = reference / "B_data.yaml"
    data = load_data(data_config, data_root)
    init_file = reference / "shared_initialization.pt"
    with init_file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != archive["initialization_file_sha256"]:
            raise ValueError("The B initialization file does not match its archived SHA256.")
    initial = torch.load(init_file, map_location="cpu", weights_only=True)

    model_file = PROJECT_ROOT / EXPERIMENT_REGISTRY[EXPERIMENT]["model"]
    model = DualStreamDetectionModel(str(model_file), ch=6, nc=2, verbose=False)
    state = {**initial["shared"], PROJECTION_KEY: initial["projection"]}
    gate = {name: tensor for name, tensor in model.state_dict().items() if name not in state}
    if set(gate) != {"fusion_convs.p3.spatial_gate.weight", "fusion_convs.p3.spatial_gate.bias"} or any(
        torch.count_nonzero(tensor).item() for tensor in gate.values()
    ):
        raise ValueError("I must inherit every B tensor and add only a zero-initialized spatial gate.")
    model.load_state_dict({**state, **gate}, strict=True)

    command = [
        sys.executable, "-u", "train.py", "--profile", "server_full", "--experiment", EXPERIMENT,
        "--data-root", str(data_root), "--coco-weights", training["pretrained"],
        "--name", "I", "--no-test-after-train", "--imgsz", *map(str, training["imgsz"]),
    ]
    for key in ("epochs", "batch", "nbs", "workers", "seed", "cls", "optimizer", "lr0", "lrf",
                "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr"):
        command.extend(("--" + key.replace("_", "-"), str(training[key])))
    if training["deterministic"]:
        command.append("--deterministic")
    if training["no_amp"]:
        command.append("--no-amp")
    if args.dry_run:
        command.extend(("--data", str(data_config), "--device", "cpu", "--dry-run"))
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        return

    output = Path(mkdtemp(prefix="ratio2_i_", dir=PROJECT_ROOT / "runs/detect"))
    config = snapshot_data(data, output, "I")
    candidate_init = output / "I_initialization.pt"
    torch.save({"shared": {**initial["shared"], **gate}, "projection": initial["projection"]}, candidate_init)
    command.extend((
        "--data", str(config), "--project", str(output), "--device", "",
        "--shared-init-weights", str(candidate_init), "--shared-init-sha256", shared_init_digest(model),
    ))
    print(f"I run directory: {output}", flush=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpu_uuid}
    subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
