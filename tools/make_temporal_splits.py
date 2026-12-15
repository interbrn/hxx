"""Rebuild the 19 RGBT-3M temporal holdouts from the original train/val lists."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from tools.make_official_val_splits import CLASSES, SIZES, SPLITS, frame_counts, frame_key, official_lists

# Inclusive raw frame numbers, fixed before training. Follow PD v1 for videos 1–4.
# Video 5 adds large fires. Videos 8–10 each have two separate time windows.
WINDOWS = {
    1: [(2084, 2332), (2584, 2830)],
    2: [(76, 115), (222, 280), (496, 535)],
    3: [(336, 535), (1496, 1605), (1966, 2075)],
    4: [(860, 1216), (2370, 2548)],
    5: [(90, 129), (360, 485), (1194, 1279)],
    8: [(65, 88), (184, 218)],
    9: [(334, 390), (678, 734)],
    10: [(486, 600), (1472, 1598)],
}
GAP = 5


def partition(official):
    """Reserve whole windows and both buffers, keeping every other sample in its original role."""
    timelines = defaultdict(list)
    for source, stems in official.items():
        for stem in stems:
            video, frame = frame_key(stem)
            timelines[video].append((frame, f"{source}/{stem}"))
    if timelines.keys() != WINDOWS.keys():
        raise ValueError("Unexpected RGBT-3M videos")

    test, gap, intervals = [], [], []
    for video, windows in WINDOWS.items():
        frames, paths = zip(*sorted(timelines[video]))
        last = None
        for first, end in windows:
            i, j = frames.index(first), frames.index(end) + 1
            if i >= j or i < GAP or j + GAP > len(paths) or (last is not None and i - last < 80):
                raise ValueError(f"Invalid holdout spacing in video{video}")
            if any(b - a not in (1, 2) for a, b in zip(frames[i:j-1], frames[i+1:j])):
                raise ValueError(f"Sampling discontinuity in video{video}, frames {first}–{end}")
            last = j
            segment = paths[i:j]
            test.extend(segment)
            gap.extend(paths[i-GAP:i] + paths[j:j+GAP])
            from_val = sum(path.startswith("val/") for path in segment)
            intervals.append([video, first, end, len(segment), len(segment) - from_val, from_val,
                              frames[i-GAP], frames[i-1], frames[j], frames[j+GAP-1]])

    reserved = set(test + gap)
    if len(reserved) != len(test) + len(gap):
        raise ValueError("Overlapping test or gap frames")
    splits = {}
    for source, stems in official.items():
        paths = (f"{source}/{stem}" for stem in stems)
        splits[source] = [path for path in paths if path not in reserved]
    return dict(splits, test=test, gap=gap), intervals


def generate(root, output):
    splits, intervals = partition(official_lists(root))
    stats = []
    for role, paths in splits.items():
        per_video = {v: np.zeros(16, dtype=int) for v in WINDOWS}
        for path in paths:
            source, stem = path.split("/")
            video, _ = frame_key(stem)
            per_video[video] += np.r_[1, frame_counts(root, source, stem)]
        totals = sum(per_video.values())
        if role != "gap" and (min(totals[1:13]) == 0 or any(row[0] == 0 for row in per_video.values())):
            raise ValueError(f"Incomplete class, size or video coverage in {role}")
        stats.append([role, "all", *totals])
        stats.extend([role, v, *row] for v, row in per_video.items())

    output.mkdir(parents=True, exist_ok=True)
    for role, paths in splits.items():
        (output / f"{role}.txt").write_text("".join(f"{p}\n" for p in paths), newline="\n")
    with (output / "intervals.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["video", "first", "last", "pairs", "from_train", "from_val",
                         "left_first", "left_last", "right_first", "right_last"])
        writer.writerows(intervals)
    with (output / "counts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = [f"{c}_{size}" for c in CLASSES for size in SIZES]
        writer.writerow(["split", "video", "pairs", *fields, *(f"{c}_frames" for c in CLASSES)])
        writer.writerows(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=SPLITS / "rgbt3m_temporal")
    args = parser.parse_args()
    generate(args.data_root, args.output)
