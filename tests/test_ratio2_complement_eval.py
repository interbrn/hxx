import pytest
import torch

from tools.run_ratio2_complements import (
    ARCHIVED_B_SHA256,
    ARCHIVED_B_VAL_SHA256,
    B_RUN,
    MAX_DET,
    auxiliary_fire_detections,
    has_archived_b_comparison,
    keep_b_person_and_aux_fire,
)


def test_class_routing_uses_entire_boxes_and_scores_from_the_selected_source():
    base = torch.tensor([[0, 0, 4, 4, 0.9, 0], [1, 0, 4, 4, 0.6, 1]])
    auxiliary = torch.tensor([[0, 0, 3, 3, 0.8, 1], [0, 1, 4, 4, 0.7, 0]])
    actual = keep_b_person_and_aux_fire([base], [auxiliary], 300)[0]
    torch.testing.assert_close(actual, torch.stack([auxiliary[1], base[1]]))


def test_fire_predictions_cannot_fill_the_person_slots():
    base = torch.tensor([[0, 0, 4, 4, 0.3, 1], [2, 3, 6, 8, 0.2, 1]])
    auxiliary = torch.tensor([[0, 0, 3, 3, 0.9, 0], [3, 1, 8, 4, 0.8, 0]])
    actual = keep_b_person_and_aux_fire([base], [auxiliary], 3)[0]
    torch.testing.assert_close(actual, torch.cat([auxiliary[:1], base]))


def test_class_routing_rejects_misaligned_batches():
    with pytest.raises(ValueError):
        keep_b_person_and_aux_fire([], [torch.empty(0, 6)], 300)


def test_auxiliary_person_cannot_use_up_fire_slots_before_class_routing():
    predictions = torch.zeros(1, 6, MAX_DET + 1)
    indices = torch.arange(MAX_DET + 1)
    predictions[0, 0] = indices.remainder(20) * 25 + 10
    predictions[0, 1] = indices.div(20, rounding_mode="floor") * 25 + 10
    predictions[0, 2:4] = 8
    predictions[0, 5, :MAX_DET] = 0.9
    predictions[0, 4, -1] = 0.8
    fire = auxiliary_fire_detections(predictions)[0]
    torch.testing.assert_close(fire, torch.tensor([[6, 381, 14, 389, 0.8, 0.0]]))


def test_archived_delta_requires_the_recorded_weight_and_validation_hashes():
    detector = {
        "config": str(B_RUN.resolve() / "B_data.yaml"),
        "weights_sha256": ARCHIVED_B_SHA256,
        "split_sha256": {"val": ARCHIVED_B_VAL_SHA256},
    }
    assert has_archived_b_comparison(detector)
    assert not has_archived_b_comparison({**detector, "weights_sha256": "different"})
    assert not has_archived_b_comparison({**detector, "split_sha256": {"val": "different"}})
