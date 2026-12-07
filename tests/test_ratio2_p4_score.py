"""Regression checks for the B-preserving P4 score sidecar."""

import torch

from tools.ratio2_p4_score import P4ScoreHead, fire_quality_targets, flatten_fire_logits, score_loss


def test_p4_head_starts_at_identity_and_learns():
    torch.manual_seed(0)
    module = P4ScoreHead(8)
    p4 = torch.randn(2, 8, 2, 3)
    scores = (torch.randn(2, 2, 8, 12), torch.randn(2, 2, 4, 6))
    correction = module(p4, scores)
    assert correction.shape == (2, 120)
    assert torch.equal(correction, torch.zeros_like(correction))
    quality = torch.zeros_like(correction)
    quality[:, :2] = 0.8
    loss = score_loss(flatten_fire_logits(scores), correction, quality)
    assert torch.isfinite(loss)
    loss.backward()
    for head in module.heads:
        assert torch.count_nonzero(head[-1].weight.grad) > 0


def test_p4_quality_targets_use_fire_and_correct_image_only():
    boxes = torch.tensor([[[40.0, 70.0], [25.0, 25.0], [20.0, 20.0], [10.0, 10.0]]]).repeat(2, 1, 1)
    batch = {
        "cls": torch.tensor([[0.0], [1.0]]),
        "batch_idx": torch.tensor([0, 1]),
        "bboxes": torch.tensor([[0.2, 0.25, 0.1, 0.1], [0.2, 0.25, 0.1, 0.1]]),
    }
    targets = fire_quality_targets(boxes, batch, (100, 200))
    torch.testing.assert_close(targets, torch.tensor([[1.0, 0.0], [0.0, 0.0]]))


def test_unreachable_fire_candidate_does_not_drive_p4_classifier():
    logits = torch.tensor([[-20.0, -2.0, 2.0]])
    correction = torch.zeros_like(logits, requires_grad=True)
    score_loss(logits, correction, torch.tensor([[0.8, 0.7, 0.0]])).backward()
    assert correction.grad[0, 0] == 0
    assert correction.grad[0, 1] < 0
    assert correction.grad[0, 2] > 0

    invisible_delta = torch.zeros(1, 1, requires_grad=True)
    empty_loss = score_loss(logits[:, :1], invisible_delta, torch.ones(1, 1))
    empty_loss.backward()
    assert empty_loss.item() == 0
    assert invisible_delta.grad.item() == 0
