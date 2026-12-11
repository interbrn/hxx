"""Fit/evaluate the reusable P4 fire-score head on a compatible frozen detector."""

import os
from pathlib import Path
from types import SimpleNamespace

import torch

from tools.ratio2_lab.archive import read_split
from tools.ratio2_p4_score import (
    FIRE_SCORE,
    SIDE_CAR_VERSION,
    capture_b_output,
    fit_sidecar,
    flatten_fire_logits,
    make_sidecar,
)
from tools.run_ratio2_extensions import sha256


def score_fingerprint(model, archive):
    if model.resolution_ratio != 2:
        raise ValueError("The P4 score sidecar expects the 2:1 feature configuration.")
    return {
        "base_sha256": sha256(model.pt_path),
        "train_list_sha256": archive.split_hashes["train"],
        "val_list_sha256": archive.split_hashes["val"],
    }


def fit_score(model, archive, output, args):
    data = archive.evaluation_data("val", output)
    if set(read_split(data["train"])) & set(read_split(data["val"])):
        raise ValueError("Training and validation lists overlap.")
    model.eval().requires_grad_(False)
    torch.manual_seed(archive.training["seed"])
    device = next(model.parameters()).device
    head = make_sidecar(model).to(device)
    fit = SimpleNamespace(
        epochs=5 if args.epochs is None else args.epochs, batch=4 if args.batch is None else args.batch,
        workers=2 if device.type == "cuda" else 0, lr=0.001, max_steps=args.max_steps,
    )
    steps = fit_sidecar(model, head, data, fit, device)
    destination = output / "score.pt"
    temp = output / "score.tmp"
    torch.save({
        "format": "ratio2_lab_p4_v1", **score_fingerprint(model, archive), "steps": steps, "fit": vars(fit),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }, temp)
    os.replace(temp, destination)
    print(f"P4 score weights: {destination}", flush=True)
    return destination


class ScorePredictor:
    def __init__(self, model, archive, path=None):
        self.base = model.eval().requires_grad_(False)
        device = next(model.parameters()).device
        expected = score_fingerprint(model, archive)
        self.sidecar = make_sidecar(model).to(device).eval()
        if path is not None:
            payload = torch.load(Path(path).resolve(strict=True), map_location="cpu", weights_only=True)
            supported = payload.get("format") == "ratio2_lab_p4_v1" or payload.get("format_version") == SIDE_CAR_VERSION
            if not supported or any(payload.get(k) != v for k, v in expected.items()):
                raise ValueError("Score weights do not belong to the selected detector and archived splits.")
            self.sidecar.load_state_dict(payload["state_dict"], strict=True)

    def __call__(self, images):
        original, p4, scores = capture_b_output(self.base, self.base, images)
        correction = self.sidecar(p4, scores)
        if torch.count_nonzero(correction) == 0:
            return original, original
        decoded = original[0].clone()
        current = decoded[:, FIRE_SCORE, :correction.shape[1]]
        updated = (flatten_fire_logits(scores) + correction).sigmoid().to(decoded.dtype)
        current.copy_(torch.where(correction != 0, updated, current))
        return original, (decoded, original[1])
