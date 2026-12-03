"""Run a controlled 2:1 concatenation comparison on Protocol A internal validation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import torch
import yaml

from tools.experiment_registry import EXPERIMENT_REGISTRY
from tools.ratio2_ab_diagnostics import (
    PROJECT_ROOT,
    inspect_real_pairs,
    load_data,
    shared_init_digest,
    write_json,
)
from ultralytics.models.yolo.detect.train import initialize_protocol_a_backbones
from ultralytics.nn.tasks import DualStreamDetectionModel, attempt_load_one_weight

EXPERIMENTS = {"A": "ratio2_concat", "B": "ratio2_cross_layer_concat"}


def expected_shared_init(weights, seed):
    """Check the common state after applying the same COCO initialization to both variants."""
    coco, _ = attempt_load_one_weight(str(weights), device=torch.device("cpu"))
    digests = []
    with torch.random.fork_rng(devices=[]):
        for experiment in EXPERIMENTS.values():
            torch.random.default_generator.manual_seed(seed)
            config = PROJECT_ROOT / EXPERIMENT_REGISTRY[experiment]["model"]
            model = DualStreamDetectionModel(str(config), ch=6, nc=2, verbose=False)
            initialize_protocol_a_backbones(model, coco)
            digests.append(shared_init_digest(model))
    if digests[0] != digests[1]:
        raise RuntimeError("A/B 的共享初始权重不一致，未启动训练。")
    return digests[0]


def select_gpus(groups, requested):
    """Resolve physical indices to UUIDs and skip devices already running compute jobs."""
    def query(*flags):
        return subprocess.check_output(
            ["nvidia-smi", *flags, "--format=csv,noheader,nounits"], text=True
        ).splitlines()

    rows = query("--query-gpu=index,uuid,memory.used,utilization.gpu")
    occupied = {row.split(",")[0].strip() for row in query("--query-compute-apps=gpu_uuid,pid")}
    free = {}
    for row in rows:
        index, uuid, memory, utilization = [value.strip() for value in row.split(",")]
        if uuid not in occupied and int(memory) < 256 and int(utilization) == 0:
            free[int(index)] = uuid
    indices = list(requested) if requested is not None else list(free)[:len(groups)]
    if len(indices) != len(groups) or len(set(indices)) != len(indices):
        raise ValueError(f"{len(groups)} 组需要 {len(groups)} 张不同的空闲物理 GPU。当前空闲：{list(free)}")
    if any(index not in free for index in indices):
        raise ValueError(f"指定 GPU 已被占用或不存在。当前空闲：{list(free)}")
    return {group: {"index": index, "uuid": free[index]} for group, index in zip(groups, indices)}


def snapshot_data(data, output, group):
    # Separate filenames avoid concurrent cache writes while retaining identical lists.
    saved = dict(data)
    for split in ("train", "val"):
        snapshot = output / f"{group}_{split}.txt"
        snapshot.write_bytes(Path(data[split]).read_bytes())
        saved[split] = str(snapshot)
    config = output / f"{group}_data.yaml"
    config.write_text(yaml.safe_dump(saved, sort_keys=False), encoding="utf-8")
    return config


def train_command(args, group, config, output, digest):
    return [
        sys.executable, "-u", "train.py", "--profile", "server_full",
        "--experiment", EXPERIMENTS[group], "--data", str(config),
        "--data-root", str(args.data_root), "--coco-weights", str(args.coco_weights),
        "--name", group, "--project", str(output), "--epochs", str(args.epochs),
        "--batch", str(args.batch), "--seed", str(args.seed),
        "--shared-init-sha256", digest, "--no-test-after-train",
        "--device", "cpu" if args.dry_run else "",
    ] + (["--dry-run"] if args.dry_run else [])


def run_group(args, group, config, output, digest, gpu):
    def run(command, stage):
        with (output / f"{group}_{stage}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            print(f"{group} {stage}: 物理 GPU {gpu['index']}，PID {process.pid}", flush=True)
            if process.wait() != 0:
                raise RuntimeError(f"{group} {stage} 失败，见 {log.name}")

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"])
    run(train_command(args, group, config, output, digest), "train")
    destination = output / group
    run([
        sys.executable, "-u", "-m", "tools.ratio2_ab_diagnostics",
        "--weights", str(destination / "weights" / "best.pt"),
        "--data", str(config), "--data-root", str(args.data_root),
        "--project", str(destination), "--device", "",
    ], "val")
    return json.loads((destination / "internal_val" / "internal_val_metrics.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("inspect", "A", "B", "both"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--data", default="configs/rgbt3m_ratio2_protocol_a.yaml")
    parser.add_argument("--coco-weights", type=Path)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch", default=16, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--gpus", nargs="+", type=int, help="Physical GPU indices, in A/B order.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.data_root = args.data_root.resolve(strict=True)
    data = load_data(args.data, args.data_root)
    if args.mode != "inspect":
        if args.coco_weights is None or not args.coco_weights.is_file():
            parser.error("训练或 dry-run 需要 --coco-weights 指向本地已有的 YOLOv8n COCO 权重。")
        args.coco_weights = args.coco_weights.resolve()
        if args.epochs < 1 or args.batch < 1:
            parser.error("--epochs 和 --batch 必须为正整数。")

    parent = PROJECT_ROOT / "runs" / "detect"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(mkdtemp(prefix=f"ratio2_ab_{stamp}_", dir=parent))
    print(f"本次输出目录 {output}", flush=True)

    if args.mode == "inspect":
        image = output / "real_pair_check.png"
        inspect_real_pairs(data, image)
        print(image, flush=True)
        return

    groups = ("A", "B") if args.mode == "both" else (args.mode,)
    configs = {group: snapshot_data(data, output, group) for group in groups}
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    digest = expected_shared_init(args.coco_weights, args.seed)
    allocation = {} if args.dry_run else select_gpus(groups, args.gpus)
    write_json(output / "comparison_manifest.json", {
        "groups": {group: EXPERIMENTS[group] for group in groups},
        "gpus": allocation, "epochs": args.epochs, "batch": args.batch, "seed": args.seed,
        "shared_init_sha256": digest,
        "coco_weights": str(args.coco_weights),
        "coco_weights_sha256": hashlib.sha256(args.coco_weights.read_bytes()).hexdigest(),
        "train_list_sha256": hashlib.sha256(Path(data["train"]).read_bytes()).hexdigest(),
        "val_list_sha256": hashlib.sha256(Path(data["val"]).read_bytes()).hexdigest(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "evaluation_split": "internal_val", "dry_run": args.dry_run,
    })
    if args.dry_run:
        for group in groups:
            subprocess.run(train_command(args, group, configs[group], output, digest), cwd=PROJECT_ROOT, check=True)
        print(f"A/B 共享初始权重 SHA256 {digest}", flush=True)
        return

    with ThreadPoolExecutor(max_workers=len(groups)) as executor:
        jobs = {
            executor.submit(run_group, args, group, configs[group], output, digest, allocation[group]): group
            for group in groups
        }
        results = {}
        failed = {}
        for job in as_completed(jobs):
            group = jobs[job]
            try:
                results[group] = job.result()
            except Exception as exc:
                failed[group] = str(exc)
                print(failed[group], file=sys.stderr, flush=True)
        write_json(output / "comparison_results.json", {"groups": results, "failures": failed})
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
