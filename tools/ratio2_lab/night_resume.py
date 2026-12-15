"""Resume a night experiment from its last complete epoch."""

import argparse
import csv
from pathlib import Path

from tools.ratio2_complement_runtime import configure_cuda_visibility


def trim_csv(path, completed):
    if not path.is_file():
        return
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames
        rows = list(reader)
    kept = [row for row in rows if float(row["epoch"]) <= completed]
    if len(kept) == len(rows):
        return
    # Metrics can reach disk just before a checkpoint write fails.
    backup = path.with_name(f"results.before_resume_{completed}.csv")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    staging = path.with_suffix(".resume.tmp")
    with staging.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(kept)
    staging.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--group", required=True)
    parser.add_argument("--gpu-uuid", required=True)
    args = parser.parse_args()
    configure_cuda_visibility(args.gpu_uuid, True, cpu=False)
    resume(args)


def resume(args):
    import torch

    from tools.ratio2_complement_runtime import check_cuda_visibility
    from tools.ratio2_lab.catalog import BY_NUMBER
    from tools.ratio2_lab.model import LabDetector
    check_cuda_visibility(args.gpu_uuid, torch.cuda.device_count())
    checkpoint = args.checkpoint.resolve(strict=True)
    experiment = BY_NUMBER[args.group]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = payload.get("ema") or payload.get("model")
    if not isinstance(model, LabDetector) or model.lab_options != experiment.changes:
        raise ValueError("Resume checkpoint does not match the requested experiment.")
    old = payload["train_args"]
    if int(old["epochs"]) != 100:
        raise ValueError("Night experiments require the archived 100-epoch schedule.")
    train_dir = checkpoint.parent.parent
    best = train_dir / "weights/best.pt"
    completed = int(payload["epoch"]) + 1
    saved_epochs = payload.get("train_results", {}).get("epoch", [])
    finalized = completed == 0 and saved_epochs and max(map(float, saved_epochs)) >= 100
    if completed >= 100 or finalized:
        if not best.is_file():
            raise FileNotFoundError("Training reached 100 epochs, but best.pt is missing.")
        print(f"Best: {best}", flush=True)
        return
    if completed <= 0 or payload.get("optimizer") is None:
        raise ValueError("Checkpoint has no recoverable epoch and optimizer state.")

    trim_csv(train_dir / "results.csv", completed)
    trainer = resume_trainer_class()(overrides={
        "model": str(checkpoint), "resume": str(checkpoint), "data": old["data"],
        "project": str(train_dir.parent), "name": train_dir.name, "exist_ok": True,
        "device": "", "epochs": 100,
    })
    if trainer.save_dir.resolve() != train_dir:
        raise ValueError("Resume must use the existing run directory.")
    trainer.train()
    if not best.is_file():
        raise FileNotFoundError("Resumed training did not produce best.pt.")
    print(f"Best: {best}", flush=True)


# Only imported by a resume child after its singleton CUDA mask has been installed.
def resume_trainer_class():
    from ultralytics.models.yolo.detect.train import ProtocolADetectionTrainer

    class RestoringTrainer(ProtocolADetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            from tools.ratio2_lab.model import LabDetector

            if not self.resume or not isinstance(weights, LabDetector):
                raise ValueError("Expected a serialized LabDetector checkpoint for resume.")
            if hasattr(weights, "criterion"):
                del weights.criterion
            return weights.float().requires_grad_(True)

        def resume_training(self, checkpoint):
            if not checkpoint or checkpoint.get("optimizer") is None:
                raise ValueError("Missing optimizer state for a resumed run.")
            saved = checkpoint["optimizer"]["param_groups"]
            current = self.optimizer.state_dict()["param_groups"]
            if len(saved) != len(current) or any(
                len(a["params"]) != len(b["params"]) for a, b in zip(saved, current, strict=True)
            ):
                raise ValueError("Optimizer parameter groups changed; waiting for a compatible checkpoint.")
            super().resume_training(checkpoint)

    return RestoringTrainer


if __name__ == "__main__":
    main()
