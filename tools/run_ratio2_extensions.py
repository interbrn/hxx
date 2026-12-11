"""Prepare one independent Protocol A fusion experiment from archived baseline tensors."""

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

from tools.experiment_registry import EXPERIMENT_REGISTRY, RATIO2_STAGE_ABLATIONS, ratio2_stage_experiment
from tools.ratio2_ab_diagnostics import PROJECT_ROOT, PROJECTION_KEY, load_data, shared_init_digest, write_json
from tools.ratio2_ab_small_fire import coco_tools
from tools.run_ratio2_ab import snapshot_data
from ultralytics.nn.modules.fusion_ratio2_extensions import IRP2PairedBatchNorm
from ultralytics.nn.tasks import DualStreamDetectionModel


EXPERIMENTS = {
    "P2P4_E": "ratio2_cross_layer_p24_mul",
    "B_G": "ratio2_cross_layer_p3_half_centered_mul",
    "B_mul": "ratio2_cross_layer_p3_pointwise_mul",
    "B_peak": "ratio2_cross_layer_ir_p2_peak_preserve",
    "B_avg": "ratio2_cross_layer_ir_p2_avg_residual",
    "B_peak_P3": "ratio2_cross_layer_p3_ir_peak_residual",
    "H_gate": "ratio2_cross_layer_ir_gated_alignment",
    "B_P2cross": "ratio2_cross_layer_p23_concat",
    "L_peak": "ratio2_cross_layer_p35_peak",
    "L_Igate": "ratio2_cross_layer_p35_igate",
}

# Layer ablations deliberately change fusion routes; keep the existing extension family intact.
TRAINING_EXPERIMENTS = EXPERIMENTS | {
    group: ratio2_stage_experiment(stages) for group, (_, stages) in RATIO2_STAGE_ABLATIONS.items()
}
PRODUCT_PARAMETERS = {
    "fusion_convs.p3.product_rgb.weight",
    "fusion_convs.p3.product_ir.weight",
    "fusion_convs.p3.product_out.weight",
}
NEW_PARAMETERS = {
    "P2P4_E": {"fusion_convs.p3.rgb_project.weight", "fusion_convs.p3.ir_project.weight"},
    "B_G": PRODUCT_PARAMETERS,
    "B_mul": PRODUCT_PARAMETERS,
    "B_peak": {"ir_p2_peak.project.weight"},
    "B_avg": {"ir_p2_avg.project.weight"},
    "B_peak_P3": {"fusion_convs.p3.peak.project.weight"},
    "H_gate": {"fusion_convs.p3.alignment_gate.weight", "fusion_convs.p3.alignment_gate.bias"},
    "B_P2cross": {"fusion_convs.p2.ir_project.weight"},
    "L_peak": {"ir_p2_peak.project.weight"},
    "L_Igate": {"fusion_convs.p3.spatial_gate.weight", "fusion_convs.p3.spatial_gate.bias"},
}
L_GROUPS = frozenset(("L_peak", "L_Igate"))
BASELINE_BY_GROUP = {"H_gate": "H", "P2P4_E": "P2P4_cross", **dict.fromkeys(L_GROUPS, "L")}
REFERENCE_EXPERIMENTS = {
    "P2P4_cross": "ratio2_cross_layer_p24",
    "B": "ratio2_cross_layer_concat",
    "H": "ratio2_cross_layer_ir_align",
    "L": "ratio2_cross_layer_p35",
}
RECIPE_ARGS = (
    "epochs", "batch", "nbs", "workers", "seed", "cls", "optimizer", "lr0", "lrf",
    "weight_decay", "warmup_epochs", "warmup_momentum", "warmup_bias_lr",
)
DATA_CONTRACT_FIELDS = (
    "protocol", "path", "train", "val", "nc", "names", "input_channels", "input_mode",
    "rgb_dir", "thermal_dir", "label_dir", "image_ext", "format", "resolution_ratio",
    "img_size", "rgb_size", "ir_size", "ir_interpolation", "ir_antialias",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_model(experiment, seed):
    config = PROJECT_ROOT / EXPERIMENT_REGISTRY[experiment]["model"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return DualStreamDetectionModel(str(config), ch=6, nc=2, verbose=False)


def verify_data_contract(data, archived):
    """Check the settings that give the same split lists their actual meaning."""
    # The training JSON stringifies the numeric keys of YAML class mappings.
    effective = json.loads(json.dumps({key: data.get(key) for key in DATA_CONTRACT_FIELDS}))
    changed = [key for key, value in effective.items() if value != archived.get(key)]
    if changed:
        raise ValueError("Reference data settings differ from the training record: " + ", ".join(changed))


def snapshot_verified_data(data, output, group, digests):
    config = snapshot_data(data, output, group)
    for split in ("train", "val"):
        if sha256(output / f"{group}_{split}.txt") != digests[f"{split}_list_sha256"]:
            raise ValueError(f"The {split} split changed while preparing {group}.")
    return config


def load_reference(reference, baseline):
    """Load and check the completed baseline's actual recipe, lists, and initialization."""
    run = reference / baseline
    manifest = json.loads((run / "experiment_manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment"] != REFERENCE_EXPERIMENTS[baseline]:
        raise ValueError(f"Expected a completed {baseline} run under {reference}.")
    if baseline == "L":
        # L's independent validation is archived separately from its training directory.
        if not (run / "weights/best.pt").is_file():
            raise ValueError("The L reference must have a trained best.pt.")
    elif not (run / "internal_val/internal_val_metrics.json").is_file():
        raise ValueError(f"The reference {baseline} is missing its independent internal validation.")
    training = manifest["training"]
    expected_recipe = {
        "augmentation": "protocol-a", "imgsz": [480, 640], "cos_lr": True,
        "no_aux": True, "mosaic": 1.0, "close_mosaic": 10,
    }
    if any(training.get(key) != value for key, value in expected_recipe.items()):
        raise ValueError(f"{baseline} must use the archived 2:1 Protocol A recipe.")
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    if (args["box"], args["dfl"]) != (7.5, 1.5):
        raise ValueError("These comparisons use box=7.5 and dfl=1.5.")

    config = reference / f"{baseline}_data.yaml"
    data = load_data(config, Path(manifest["data_root"]).resolve(strict=True))
    verify_data_contract(data, manifest["resolved_data"])
    init_file = reference / ("H_initialization.pt" if baseline == "H" else "shared_initialization.pt")
    digests = {
        "coco_weights_sha256": sha256(training["pretrained"]),
        "train_list_sha256": sha256(data["train"]),
        "val_list_sha256": sha256(data["val"]),
        "initialization_file_sha256": sha256(init_file),
    }
    if baseline in {"B", "L", "P2P4_cross"}:
        archive = json.loads((reference / "comparison_manifest.json").read_text(encoding="utf-8"))
        if archive["groups"].get(baseline) != REFERENCE_EXPERIMENTS[baseline] or any(
            archive.get(key) != value for key, value in digests.items()
        ):
            raise ValueError(f"The {baseline} weights or split lists differ from their archived digests.")
    initial = torch.load(init_file, map_location="cpu", weights_only=True)
    state = dict(initial["shared"])
    if initial["projection"] is not None:
        state[PROJECTION_KEY] = initial["projection"]
    if baseline == "H":
        source = build_model(REFERENCE_EXPERIMENTS[baseline], training["seed"])
        source.load_state_dict(state, strict=True)
        receipt = json.loads((run / "shared_initialization.json").read_text(encoding="utf-8"))
        projection_bytes = state[PROJECTION_KEY].cpu().contiguous().numpy().tobytes()
        if (
            shared_init_digest(source) != training["shared_init_sha256"]
            or hashlib.sha256(projection_bytes).hexdigest() != receipt["projection_sha256"]
        ):
            raise ValueError("The H tensors differ from their archived initialization digests.")
    return config, data, training, state, digests


def initialize_stage_candidate(group, model, state):
    """Keep archived common tensors and construct only the selected IR projections."""
    _, stages = RATIO2_STAGE_ABLATIONS[group]
    if model.fusion_type != "cross_layer_stage_concat" or tuple(model.yaml["cross_layer_stages"]) != stages:
        raise ValueError(f"{group} must use the registered native stages {stages}.")
    candidate = model.state_dict()
    added = {f"fusion_convs.{stage}.ir_project.weight" for stage in stages if stage != "p3"}
    removed = {PROJECTION_KEY} if "p3" not in stages else set()
    if "p5" in stages:
        p4_end = model.FUSION_LAYER_INDICES["p4"] + 1
        tail_prefixes = tuple(f"backbone_ir.{index}." for index in range(p4_end, len(model.backbone_rgb)))
        removed.update(name for name in state if name.startswith(tail_prefixes))
    if candidate.keys() - state.keys() != added or state.keys() - candidate.keys() != removed:
        raise ValueError(f"{group} has unexpected changes to the archived baseline tensors.")
    inherited = {name: tensor for name, tensor in state.items() if name not in removed}
    model.load_state_dict({**candidate, **inherited}, strict=True)
    return model


def initialize_candidate(group, state, seed):
    model = build_model(TRAINING_EXPERIMENTS[group], seed)
    if group in RATIO2_STAGE_ABLATIONS:
        return initialize_stage_candidate(group, model, state)
    candidate = model.state_dict()
    if group == "B_peak_P3":
        peak_statistics = {
            f"{module_name}.peak_{name}": state[f"{module_name}.{name}"]
            for module_name, module in model.named_modules()
            if isinstance(module, IRP2PairedBatchNorm)
            for name in module.STATISTICS
        }
        state = {**state, **peak_statistics}
    if state.keys() - candidate.keys() or candidate.keys() - state.keys() != NEW_PARAMETERS[group]:
        raise ValueError(f"{group} must inherit every baseline tensor and add only its declared parameters.")
    if group == "P2P4_E":
        key = "fusion_convs.p3.project.0.weight"
        shared = state[key]
        expanded = candidate[key].clone()
        width = shared.shape[1]
        if expanded[:, :width].shape != shared.shape or expanded.shape[1] - width != 8:
            raise ValueError("E must append exactly eight product channels to the original P3 projection.")
        expanded[:, :width].copy_(shared)
        state = {**state, key: expanded}
    model.load_state_dict({**candidate, **state}, strict=True)
    return model


def training_environment(gpu_uuid, allow_shared_gpu=False):
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_uuid or ""):
        raise ValueError("Use --gpu-uuid with the full physical GPU UUID for training.")
    if not allow_shared_gpu:
        processes = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True,
        )
        occupied = {row.split(",", 1)[0].strip().casefold() for row in processes.splitlines()}
        if gpu_uuid.casefold() in occupied:
            raise ValueError("The requested GPU is busy. Choose an idle GPU or confirm sharing with --allow-shared-gpu.")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_uuid}
    subprocess.run(
        [
            sys.executable, "-c",
            "import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.device_count() == 1 else 1)",
        ],
        cwd=PROJECT_ROOT, env=env, check=True,
    )
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=TRAINING_EXPERIMENTS)
    parser.add_argument("--reference-run", required=True, type=Path, help="Parent of the completed baseline run.")
    parser.add_argument("--gpu-uuid", help="Physical GPU UUID for training.")
    parser.add_argument("--allow-shared-gpu", action="store_true", help="Explicitly allow sharing a busy GPU.")
    parser.add_argument("--dry-run", action="store_true", help="Check archived tensors and resolve CPU arguments.")
    args = parser.parse_args()

    group = args.group
    experiment = TRAINING_EXPERIMENTS[group]
    stage_ablation = RATIO2_STAGE_ABLATIONS.get(group)
    baseline = BASELINE_BY_GROUP.get(group, "B")
    reference = args.reference_run.resolve(strict=True)
    config, data, training, state, digests = load_reference(reference, baseline)
    model = initialize_candidate(group, state, training["seed"])

    command = [
        sys.executable, "-u", "train.py", "--profile", "server_full", "--experiment", experiment,
        "--name", group, "--data-root", data["path"], "--coco-weights", training["pretrained"],
        "--imgsz", *map(str, training["imgsz"]), "--no-test-after-train",
    ]
    for key in RECIPE_ARGS:
        command.extend(("--" + key.replace("_", "-"), str(training[key])))
    if training["deterministic"]:
        command.append("--deterministic")
    if training["no_amp"]:
        command.append("--no-amp")
    if args.dry_run:
        command.extend(("--data", str(config), "--device", "cpu", "--dry-run"))
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        return

    if stage_ablation or group == "P2P4_E":
        coco_tools()
    env = training_environment(args.gpu_uuid, args.allow_shared_gpu)
    parent = PROJECT_ROOT / "runs" / "detect"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix=f"ratio2_{group}_", dir=parent))
    config = snapshot_verified_data(data, output, group, digests)
    init_path = output / "shared_initialization.pt"
    candidate = model.state_dict()
    projection = candidate.pop(PROJECTION_KEY, None)
    torch.save({"shared": candidate, "projection": projection}, init_path)
    include_projection = bool(stage_ablation) or group in {"B_avg", "B_peak_P3", "P2P4_E"} or group in L_GROUPS
    digest = shared_init_digest(model, include_projection=include_projection)
    if include_projection:
        command.append("--shared-init-include-projection")
    write_json(output / "comparison_manifest.json", {
        "groups": {group: experiment},
        "baseline": stage_ablation[0] if stage_ablation else baseline,
        "reference_run": str(reference),
        **({
            "initialization_reference_group": baseline,
            "native_cross_layer_stages": stage_ablation[1],
            "ir_backbone_layers": len(model.backbone_ir),
        } if stage_ablation else {}),
        "gpu_uuid": args.gpu_uuid,
        "allow_shared_gpu": args.allow_shared_gpu,
        "training": {key: training[key] for key in RECIPE_ARGS},
        "box": 7.5,
        "dfl": 1.5,
        **digests,
        "reference_initialization_file_sha256": digests["initialization_file_sha256"],
        "initialization_file_sha256": sha256(init_path),
        "shared_init_sha256": digest,
        **({"shared_init_includes_projection": True} if include_projection else {}),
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

    if group == "P2P4_E":
        subprocess.run(
            [
                sys.executable, "-u", "-m", "tools.ratio2_budget_validation",
                "--baseline", str(reference / baseline / "weights/best.pt"),
                "--candidate", str(output / group / "weights/best.pt"),
                "--data", str(config), "--data-root", data["path"],
                "--project", str(output / "val_compare"), "--device", "",
            ],
            cwd=PROJECT_ROOT, env=env, check=True,
        )
    elif stage_ablation or group in L_GROUPS:
        destination = output / group
        subprocess.run(
            [
                sys.executable, "-u", "-m", "tools.ratio2_ab_diagnostics",
                "--weights", str(destination / "weights" / "best.pt"),
                "--data", str(config), "--data-root", data["path"],
                "--project", str(destination), "--device", "",
            ],
            cwd=PROJECT_ROOT, env=env, check=True,
        )


if __name__ == "__main__":
    main()
