"""Single-experiment CLI. Nothing is executed without an explicit action flag."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from tools.ratio2_complement_runtime import configure_cuda_visibility
from tools.ratio2_lab.catalog import BY_NAME, BY_NUMBER, EXP, EXTRA_CONTROLS


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "runs/detect/ratio2_lab"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="Print the complete numbered catalog.")
    parser.add_argument("--group", help="Experiment number or name from --list.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="Validate preparation; the default.")
    action.add_argument("--train", action="store_true", help="Run one selected train experiment.")
    action.add_argument("--eval", action="store_true", help="Evaluate --weights for a trained experiment.")
    action.add_argument("--run", action="store_true", help="Run one frozen probe or output experiment.")
    action.add_argument("--fit-score", action="store_true", help="Train only the Fire_P4_score sidecar.")
    parser.add_argument("--eval-after", action="store_true", help="Run internal val after explicit --train.")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--weights", type=Path, help="Checkpoint to evaluate, probe, or warm-start from.")
    parser.add_argument("--init-from-best", action="store_true", help="Warm start, with a new optimizer and schedule.")
    parser.add_argument("--donor", help="Override the archived donor group for routing, box swaps or ROI.")
    parser.add_argument("--donor-weights", type=Path, help="Explicit donor checkpoint with --donor.")
    parser.add_argument("--score-weights", type=Path, help="Sidecar checkpoint produced by --fit-score.")
    parser.add_argument("--roi-count", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--max-steps", type=int, help="Limit the optimizer steps of --fit-score.")
    parser.add_argument("--smoke-images", type=int, choices=range(1, 33), metavar="1..32")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", type=int, help="Physical NVIDIA index, resolved to UUID before importing torch.")
    gpu.add_argument("--gpu-uuid")
    parser.add_argument("--allow-shared-gpu", action="store_true")
    args = parser.parse_args()
    if args.list:
        if args.group or args.train or args.eval or args.run or args.fit_score:
            parser.error("--list is a standalone action.")
        return args, None

    exp = BY_NUMBER.get(args.group) or BY_NAME.get(args.group)
    if exp is None:
        parser.error("Select --group by name or number; use --list to see all choices.")
    if any(value is not None and value < 1 for value in (args.epochs, args.batch, args.max_steps)):
        parser.error("Epochs, batch and max steps must be positive.")
    if (args.train and exp.kind != "train") or (args.run and exp.kind == "train"):
        parser.error("Use --train for a train group and --run for probes/output groups.")
    if args.eval and (exp.kind != "train" or not args.weights):
        parser.error("--eval requires a train group and an explicit --weights.")
    if args.fit_score and exp.name != "Fire_P4_score":
        parser.error("--fit-score applies to group 43 only.")
    if args.eval_after and not args.train:
        parser.error("--eval-after requires --train.")
    if args.init_from_best and (exp.kind != "train" or args.eval):
        parser.error("Warm starts require a train group.")
    if args.weights and exp.kind == "train" and not (args.init_from_best or args.eval):
        parser.error("Train --weights requires --init-from-best.")
    if args.max_steps is not None and not args.fit_score:
        parser.error("--max-steps is for the score sidecar; use --epochs for detector training.")
    if (args.train or args.fit_score) and (args.split != "val" or args.smoke_images):
        parser.error("Training uses the archived train split; smoke-images is evaluation-only.")
    if (args.donor and exp.changes.get("mode") not in {"route", "box", "roi"}) or (args.donor_weights and not args.donor):
        parser.error("Custom donors require a compatible output group and --donor.")
    if args.score_weights and (exp.name != "Fire_P4_score" or args.fit_score):
        parser.error("Score weights apply to evaluation of group 43.")
    if exp.name == "Fire_P4_score" and args.run and not (args.score_weights or args.smoke_images):
        parser.error("Evaluate a fitted --score-weights file, or use --smoke-images for the identity check.")

    args.dry_run = not (args.train or args.eval or args.run or args.fit_score)
    if args.allow_shared_gpu and args.gpu is None and not args.gpu_uuid:
        parser.error("--allow-shared-gpu requires a physical --gpu or --gpu-uuid.")
    if args.gpu is not None and not args.dry_run:
        if args.gpu < 0:
            parser.error("GPU index must be nonnegative.")
        try:
            args.gpu_uuid = subprocess.check_output(
                ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                text=True, stderr=subprocess.PIPE,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(f"Could not resolve physical GPU: {error}")
    if args.train and not args.gpu_uuid:
        parser.error("Select a physical GPU for formal detector training.")
    try:
        configure_cuda_visibility(args.gpu_uuid, args.allow_shared_gpu, cpu=args.dry_run or args.gpu_uuid is None)
    except ValueError as error:
        parser.error(str(error))
    return args, exp


def main():
    args, exp = parse_args()
    if args.list:
        for entry in EXP + EXTRA_CONTROLS:
            print(json.dumps(asdict(entry), ensure_ascii=False))
        return

    import torch

    from tools.ratio2_complement_runtime import check_cuda_visibility
    from tools.ratio2_lab.archive import Archive, load_detector, make_run, save_receipt
    from tools.run_ratio2_extensions import sha256

    device = torch.device("cuda:0" if args.gpu_uuid and not args.dry_run else "cpu")
    if device.type == "cuda":
        check_cuda_visibility(args.gpu_uuid, torch.cuda.device_count())
    else:
        torch.set_num_threads(min(2, torch.get_num_threads()))
    archive = Archive(exp.reference)

    def eval_weights(weights):
        from tools.ratio2_lab.evaluate import evaluate

        from ultralytics.utils import yaml_load

        model = load_detector(weights, device)
        cfg = yaml_load(str(archive.config))
        layout = ("fusion_type", "cross_layer_stages")
        if (
            model.resolution_ratio != exp.changes.get("ratio", 2)
            or getattr(model, "lab_options", None) != exp.changes
            or any(model.yaml.get(key) != cfg.get(key) for key in layout)
        ):
            raise ValueError("Checkpoint architecture differs from the selected experiment.")
        output = make_run(exp.name, args.split, args.output_root)
        save_receipt(output, exp, archive, phase="eval", split=args.split, gpu_uuid=args.gpu_uuid,
                     weights=str(weights), weights_sha256=sha256(weights), smoke_images=args.smoke_images)
        return evaluate(archive, model, exp, args, output, None, {})

    if args.eval:
        eval_weights(args.weights.resolve(strict=True))
    elif exp.kind == "train":
        from tools.ratio2_lab.train import fit

        best = fit(exp, archive, args, device)
        if args.eval_after:
            eval_weights(best)
    elif args.dry_run:
        donors = [args.donor] if args.donor else exp.changes.get("donors", [])
        for donor in donors:
            archive.compatible_with(Archive(donor))
        for key in ("weights", "donor_weights", "score_weights"):
            path = getattr(args, key)
            if path is not None:
                path.resolve(strict=True)
        print(json.dumps({**asdict(exp), "archive": archive.receipt(), "status": "dry_run"}, ensure_ascii=False))
    elif exp.kind == "probe":
        from tools.ratio2_lab.probe import run_probe

        run_probe(exp, archive, args, device)
    else:
        from tools.ratio2_lab.output import run_output

        run_output(exp, archive, args, device)


if __name__ == "__main__":
    main()
