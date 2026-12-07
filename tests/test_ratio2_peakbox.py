import torch

from tools.ratio2_peakbox import replace_peakbox_coordinates


def test_replacement_uses_rgb_native_area_and_keeps_scores_and_persons():
    source = torch.tensor([
        [10, 6, 42, 38, 0.80, 0],  # Native area 256, included.
        [100, 6, 164, 70, 0.70, 0],  # Native area 1024, excluded.
        [10, 100, 42, 132, 0.24, 0],  # Below the geometry-refinement confidence.
        [200, 6, 232, 38, 0.90, 1],
    ])
    peak = torch.tensor([
        [12, 6, 44, 38, 0.54, 0],
        [102, 6, 166, 70, 0.94, 0],
        [12, 100, 44, 132, 0.94, 0],
        [202, 6, 234, 38, 0.94, 0],
    ])
    out, changed = replace_peakbox_coordinates(source, peak, (208, 220), (98, 100), ((2, 2), (10, 6)))
    expected = source.clone()
    expected[0, :4] = peak[0, :4]
    assert changed == 1
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert source[0, 0].item() == 10


def test_pairing_reserves_each_donor_once_and_breaks_ties_by_l_row_order():
    l = torch.tensor([[0, 0, 16, 16, 0.8, 0], [2, 0, 18, 16, 0.7, 0]])
    peak = torch.tensor([[1, 0, 17, 16, 0.9, 0]])
    out, changed = replace_peakbox_coordinates(l, peak, (64, 64), (64, 64), ((1, 1), (0, 0)))
    assert changed == 1
    torch.testing.assert_close(out[0, :4], peak[0, :4])
    torch.testing.assert_close(out[1], l[1])


def test_donor_must_be_a_confident_overlapping_fire_box():
    l = torch.tensor([[0, 0, 20, 20, 0.8, 0]])
    peak = torch.tensor([
        [0, 0, 20, 20, 0.24, 0],
        [0, 0, 20, 20, 0.90, 1],
        [1, 0, 1, 16, 0.95, 0],
        [22, 22, 54, 54, 0.90, 0],
    ])
    out, changed = replace_peakbox_coordinates(l, peak, (64, 64), (64, 64), ((1, 1), (0, 0)))
    assert changed == 0
    assert out is l


def test_swap_cannot_create_a_duplicate_with_a_below_threshold_fire_box():
    l = torch.tensor([[0, 0, 24, 24, 0.90, 0], [5, 0, 29, 24, 0.18, 0]])
    peak = torch.tensor([[4, 0, 28, 24, 0.85, 0]])
    out, changed = replace_peakbox_coordinates(l, peak, (64, 64), (64, 64), None)
    assert changed == 0
    assert out is l


def test_swap_considers_previously_accepted_geometry():
    l = torch.tensor([[0, 0, 24, 24, 0.90, 0], [8, 0, 32, 24, 0.80, 0]])
    peak = torch.tensor([[3, 0, 27, 24, 0.85, 0], [5, 0, 29, 24, 0.75, 0]])
    out, changed = replace_peakbox_coordinates(l, peak, (64, 64), (64, 64), None)
    assert changed == 1
    torch.testing.assert_close(out[:, :4], torch.stack((peak[0, :4], l[1, :4])))
