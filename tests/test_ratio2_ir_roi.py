"""Regression tests for paired hot-ROI inference and B-preserving merge."""

import pytest
import torch
import torch.nn.functional as F

from tools import ratio2_ir_roi
from tools.ratio2_ir_roi import IRROIPredictor, RGBRegion, find_ir_regions, map_fire_boxes, merge_fire_boxes, paired_crop


def test_constant_image_skips_roi_and_preserves_baseline_identity():
    image = torch.zeros((1, 6, 480, 640))
    baseline = [torch.tensor([[120.0, 100.0, 140.0, 125.0, 0.8, 1.0]])]

    def fail_if_called(_):
        pytest.fail("the ROI model must not run on a constant frame")

    predictor = IRROIPredictor(fail_if_called)
    assert predictor(image, baseline) is baseline
    assert predictor.last_regions == [[]]
    assert predictor.stats["roi_forward_calls"] == 0


def test_independent_hotspots_map_to_even_rgb_crops():
    ir = torch.zeros((2, 3, 240, 320))
    ir[0, :, 3:6, 301:304] = 1.0
    ir[0, :, 210:213, 11:14] = 0.9
    regions = find_ir_regions(ir, max_rois=2)
    assert regions == [[RGBRegion(320, 0, 640, 240), RGBRegion(0, 240, 320, 480)], []]


def test_zoom_keeps_native_ir_ratio_and_rgb_canvas_coordinates():
    region = RGBRegion(320, 240, 640, 480)
    native_ir = torch.zeros((1, 3, 240, 320))
    native_ir[:, :, 120:, 160:] = 0.9
    image = torch.zeros((1, 6, 480, 640))
    image[:, 3:, 240:, 320:] = 0.5
    crop = paired_crop(image, native_ir, 0, region)
    assert crop.shape == image.shape
    torch.testing.assert_close(F.interpolate(crop[:, :3], (240, 320), mode="area"), torch.full_like(native_ir, 0.9))
    torch.testing.assert_close(crop[:, 3:], torch.full_like(crop[:, 3:], 0.5))
    local = torch.tensor([
        [100.0, 40.0, 120.0, 60.0, 0.3, 0.0],
        [0.0, 0.0, 120.0, 120.0, 0.9, 0.0],  # Too large after inverse zoom.
        [float("nan"), 40.0, 120.0, 60.0, 0.8, 0.0],
        [100.0, 40.0, 120.0, 60.0, 0.8, 1.0],
    ])
    mapped = map_fire_boxes(local, region, (480, 640), max_area=1024.0)
    torch.testing.assert_close(mapped, torch.tensor([[370.0, 260.0, 380.0, 270.0, 0.3, 0.0]]))


def test_merge_protects_person_and_strong_b_and_replaces_weak_duplicate():
    baseline = torch.tensor([
        [10.0, 10.0, 25.0, 25.0, 0.62, 1.0],
        [30.0, 30.0, 44.0, 44.0, 0.70, 0.0],
        [60.0, 60.0, 74.0, 74.0, 0.12, 0.0],
    ])
    crop = torch.tensor([
        [31.0, 30.0, 45.0, 44.0, 0.91, 0.0],  # Protected by a strong B fire.
        [61.0, 60.0, 75.0, 74.0, 0.55, 0.0],  # Stronger matching crop replaces weak B.
        [100.0, 100.0, 112.0, 111.0, 0.16, 0.0],
        [101.0, 100.0, 113.0, 111.0, 0.13, 0.0],  # Duplicate crop detection is suppressed.
    ])
    merged, added, replaced = merge_fire_boxes(baseline, crop, max_det=4)
    assert (added, replaced) == (1, 1)
    assert torch.equal(merged[:2], baseline[:2])
    torch.testing.assert_close(merged[2], crop[1])
    torch.testing.assert_close(merged[3], crop[2])
    capped, added, _ = merge_fire_boxes(baseline, crop, max_det=3)
    assert len(capped) == 3 and added == 0
    assert torch.equal(capped[0], baseline[0])


def test_roi_admission_is_independent_of_fixed_error_threshold():
    image = torch.zeros((1, 6, 480, 640))
    image[:, :3, 240:246, 320:326] = 1.0
    empty = [torch.zeros((0, 6))]

    def model(crops):
        assert crops.shape == (1, 6, 480, 640)
        # The fire still qualifies when this same box scores higher for person.
        return torch.tensor([[[320, 290], [240, 160], [20, 20], [20, 20], [0.15, 0.02], [0.80, 0.95]]])

    low_gate = IRROIPredictor(model, roi_conf=0.10)
    merged = low_gate(image, empty)
    torch.testing.assert_close(merged[0][:, 4:], torch.tensor([[0.15, 0.0]]))
    assert low_gate.stats["fire_added"] == 1
    assert len(IRROIPredictor(model, roi_conf=0.25)(image, empty)[0]) == 0


def test_internal_crop_edge_cannot_turn_truncated_box_into_small_fire():
    detection = torch.tensor([[-200.0, 200.0, 8.0, 220.0, 0.9, 0.0]])
    inside = map_fire_boxes(detection, RGBRegion(160, 120, 480, 360), (480, 640), max_area=1024.0)
    assert len(inside) == 0
    outside = map_fire_boxes(detection, RGBRegion(0, 120, 320, 360), (480, 640), max_area=1024.0)
    torch.testing.assert_close(outside, torch.tensor([[0.0, 220.0, 4.0, 230.0, 0.9, 0.0]]))


def test_oversized_crop_boxes_do_not_use_up_small_fire_slots(monkeypatch):
    region = RGBRegion(160, 120, 480, 360)
    monkeypatch.setattr(ratio2_ir_roi, "find_ir_regions", lambda *args: [[region]])
    ys, xs = torch.meshgrid(torch.arange(5) * 96 + 48, torch.arange(4) * 160 + 80, indexing="ij")
    large = torch.stack((xs.flatten(), ys.flatten(), torch.full((20,), 80), torch.full((20,), 80),
                         torch.full((20,), 0.98), torch.zeros(20)))
    small = torch.tensor([[320.0, 224.0, 16.0, 16.0, 0.24, 0.1]]).T
    decoded = torch.cat((large, small), dim=1)[None]
    runner = IRROIPredictor(lambda images: decoded)
    actual = runner(torch.zeros(1, 6, 480, 640), [torch.empty(0, 6)])[0]
    torch.testing.assert_close(actual, torch.tensor([[316.0, 228.0, 324.0, 236.0, 0.24, 0.0]]))


def test_protected_duplicate_cannot_suppress_independent_neighbor_in_same_crop(monkeypatch):
    region = RGBRegion(160, 120, 480, 360)
    monkeypatch.setattr(ratio2_ir_roi, "find_ir_regions", lambda *args: [[region]])
    baseline = torch.tensor([[200.0, 160.0, 210.0, 170.0, 0.7, 0.0]])
    decoded = torch.tensor([[[94.0, 96.0], [90.0, 90.0], [20.0, 20.0], [20.0, 20.0], [0.95, 0.5], [0.0, 0.0]]])
    runner = IRROIPredictor(lambda images: decoded)
    actual = runner(torch.zeros(1, 6, 480, 640), [baseline])[0]
    expected = torch.cat((baseline, torch.tensor([[203.0, 160.0, 213.0, 170.0, 0.5, 0.0]])))
    torch.testing.assert_close(actual, expected)


def test_valid_rescue_competes_with_weak_b_fire_when_detection_cap_is_full():
    baseline = torch.tensor([
        [10.0, 10.0, 25.0, 25.0, 0.01, 1.0],
        [30.0, 30.0, 44.0, 44.0, 0.7, 0.0],
        [60.0, 60.0, 74.0, 74.0, 0.04, 0.0],
    ])
    rescue = torch.tensor([[100.0, 100.0, 112.0, 111.0, 0.5, 0.0]])
    merged, added, replaced = merge_fire_boxes(baseline, rescue, max_det=3)
    assert (added, replaced) == (1, 0)
    torch.testing.assert_close(merged, torch.cat((baseline[:2], rescue)))



def test_uncovered_hotspot_skips_stronger_peak_already_detected_by_l():
    ir = torch.zeros((1, 3, 32, 32))
    ir[:, :, 6, 6] = 1.0
    ir[:, :, 23, 24] = 0.7
    l_fire = [torch.tensor([[8, 8, 18, 18]])]
    proposals = find_ir_regions(ir, max_rois=1, covered_by=l_fire)
    assert len(proposals[0]) == 1
    assert proposals[0][0].hotspot_xy == (49, 47)


def test_hotspot_roi_retains_only_fire_boxes_covering_the_trigger():
    region = RGBRegion(0, 0, 32, 32, (17, 17))
    local = torch.tensor([[28, 28, 40, 40, 0.6, 0], [2, 2, 16, 16, 0.9, 0]])
    mapped = map_fire_boxes(local, region, (64, 64), 1024)
    torch.testing.assert_close(mapped, torch.tensor([[14, 14, 20, 20, 0.6, 0]]))


def test_hotspot_roi_does_not_treat_letterbox_padding_as_a_peak():
    runner = IRROIPredictor(lambda _: pytest.fail("padding must not launch a crop"), uncovered_hotspot_only=True)
    image = torch.zeros(1, 6, 64, 64)
    image[:, :3, :9] = 1.0
    image[:, :3, 55:] = 1.0
    baseline = [torch.empty(0, 6)]
    assert runner(image, baseline, image_geometry=[((46, 64), ((1, 1), (0, 9)))]) is baseline
    assert runner.last_regions == [[]]


def test_hotspot_roi_keeps_the_correct_peak_coordinates_after_excluding_padding():
    ir = torch.zeros(1, 3, 32, 32)
    ir[:, :, :5] = 1.0
    ir[:, :, 19, 21] = 0.6
    regions = find_ir_regions(
        ir, covered_by=[torch.empty(0, 4)], content_bounds=[(0, 9, 64, 55)], max_rois=1,
    )
    assert regions[0][0].hotspot_xy == (43, 39)


def test_hotspot_roi_uses_native_fire_area_without_changing_canvas_coordinates():
    region = RGBRegion(0, 0, 64, 64, (21, 21))
    boxes = torch.tensor([[20, 20, 64, 64, 0.8, 0], [20, 20, 50, 50, 0.7, 0]])
    geometry = ((128, 128), ((0.5, 0.5), (0, 0)))
    mapped = map_fire_boxes(boxes, region, (128, 128), 1024, image_geometry=geometry)
    torch.testing.assert_close(mapped, torch.tensor([[10, 10, 25, 25, 0.7, 0]]))


def test_hotspot_roi_counts_eligible_crops_rejected_by_detection_cap():
    baseline = torch.tensor([[0, 0, 10, 10, 0.9, 1], [20, 0, 30, 10, 0.9, 0]])
    candidate = torch.tensor([[40, 0, 50, 10, 0.8, 0]])
    stats = {"roi_candidates_rejected_by_cap": 0}
    merged, added, replaced = merge_fire_boxes(baseline, candidate, max_det=2, cap_stats=stats)
    torch.testing.assert_close(merged, baseline)
    assert (added, replaced) == (0, 0)
    assert stats["roi_candidates_rejected_by_cap"] == 1
