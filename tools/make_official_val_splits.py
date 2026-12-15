"""Keep RGBT-3M official val intact. Hold out whole, uninterrupted train runs by video."""

import argparse
import csv
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

SPLITS = Path(__file__).resolve().parents[1] / "splits"
# Approx. 1/7 of each video's training pool. Two natural end runs make 1,122 exact.
QUOTAS = {1: 23, 2: 13, 3: 40, 4: 33, 5: 24, 8: 6, 9: 11, 10: 11}
SHORT = {3: 5, 8: 4}
CLASSES = ("smoke", "fire", "person")
SIZES = ("tiny", "small", "medium", "large")


def frame_key(stem):
    video, frame = stem.split("_frame_")
    return int(video.removeprefix("video")), int(frame)


def official_lists(root):
    lists = {}
    for role, expected in (("train", 7854), ("val", 3366)):
        file = f"{role}.txt"
        stems = (root / file).read_text().splitlines()
        if stems != (SPLITS / "rgbt3m" / file).read_text().splitlines() or len(stems) != expected:
            raise ValueError(f"{file} differs from RGBT-3M official list")
        lists[role] = stems
    if len(set(lists["train"] + lists["val"])) != 11220:
        raise ValueError("Duplicate frame in official lists")
    return lists


def frame_counts(root, role, stem):
    for folder in ("RGB", "IR"):
        image = root / folder / role / f"{stem}.jpg"
        if not image.is_file():
            raise FileNotFoundError(image)
    label = root / "labels" / role / f"{stem}.txt"
    counts = np.zeros((3, 4), dtype=int)
    # Same validity checks and deduplication as FLAME2Dataset.load_label.
    rows = {tuple(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()}
    for cls, x, y, w, h in rows:
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            continue
        if cls not in (0, 1, 2):
            raise ValueError(f"Unexpected class in {label}")
        area = round(w * 640) * round(h * 480)
        counts[int(cls), sum(area >= edge**2 for edge in (16, 32, 96))] += 1
    return np.r_[counts.ravel(), counts.any(axis=1)]


def candidates(timeline, pool):
    """Never join across a val frame or a missing portion of a recording."""
    for is_train, group in groupby(timeline, key=pool.__contains__):
        run = list(group)
        ids = [frame_key(s)[1] for s in run]
        if is_train and all(0 < b - a <= 2 for a, b in zip(ids, ids[1:])):
            yield run


def choose_runs(video, timeline, pool, counts):
    """Exchange one run at a time to match per-video box and positive-frame counts."""
    runs = list(candidates(timeline, pool))
    full = [r for r in runs if len(r) == 7]
    fixed = [r for r in runs if len(r) == SHORT.get(video)]
    if len(fixed) != int(video in SHORT):
        raise ValueError(f"Unexpected edge runs in video{video}")
    n = QUOTAS[video] - len(fixed)
    selected = np.linspace(2, len(full) - 3, n).round().astype(int)
    features = np.array([sum(counts[s] for s in r) for r in full])
    train = [s for s in timeline if s in pool]
    totals = sum(counts[s] for s in train)
    target = totals * ((7 * n + sum(map(len, fixed))) / len(train))
    # If two distinct runs contain a class, keep it on both sides of the split.
    shared = (features[:, -3:] > 0).sum(axis=0) >= 2
    fixed_counts = sum(counts[s] for r in fixed for s in r)
    # Keep at least one intervening training run. Weights avoid neglecting rare sizes.
    for _ in range(30):
        old = selected.copy()
        for j, current in enumerate(selected):
            others = np.delete(selected, j)
            allowed = (abs(np.arange(len(full))[:, None] - others) > 1).all(axis=1)
            proposal = features + fixed_counts + features[others].sum(axis=0)
            loss = ((proposal - target)**2 / np.maximum(target, 1)).sum(axis=1)
            positives = proposal[:, -3:][:, shared]
            allowed &= ((positives > 0) & (positives < totals[-3:][shared])).all(axis=1)
            loss[~allowed] = np.inf
            best = loss.argmin()
            if loss[best] < loss[current]:
                selected[j] = best
        if np.array_equal(old, selected):
            break
    held = (features[selected].sum(axis=0) + fixed_counts)[-3:][shared]
    if not ((held > 0) & (held < totals[-3:][shared])).all():
        raise ValueError(f"Incomplete class coverage in video{video}")
    return sorted(fixed + [full[i] for i in selected], key=lambda r: frame_key(r[0]))


def generate(root, output):
    official = official_lists(root)
    pool = set(official["train"])
    timelines = defaultdict(list)
    counts = {}
    for role, stems in official.items():
        for stem in stems:
            timelines[frame_key(stem)[0]].append(stem)
            counts[stem] = frame_counts(root, role, stem)
    windows = []
    for video in sorted(timelines):
        timeline = sorted(timelines[video], key=frame_key)
        windows.extend(choose_runs(video, timeline, pool, counts))

    held = {s for r in windows for s in r}
    if len(held) != 1122 or not held <= pool:
        raise ValueError("Invalid test set")
    splits = {
        "train": [s for s in official["train"] if s not in held],
        "val": official["val"],
        "test": [s for r in windows for s in r],
    }
    stats = []
    for role, stems in splits.items():
        for video in (None, *QUOTAS):
            subset = [s for s in stems if video is None or frame_key(s)[0] == video]
            totals = np.sum([counts[s] for s in subset], axis=0)
            if not subset or (video is None and min(totals[:12]) == 0):
                raise ValueError(f"Missing video or class/size coverage in {role}")
            stats.append([role, video or "all", len(subset), *totals])

    output.mkdir(parents=True, exist_ok=True)
    for role, stems in splits.items():
        source = "val" if role == "val" else "train"
        (output / f"{role}.txt").write_text("".join(f"{source}/{s}\n" for s in stems), newline="\n")
    with (output / "counts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = [f"{c}_{size}" for c in CLASSES for size in SIZES]
        writer.writerow(["split", "video", "pairs", *fields, *(f"{c}_frames" for c in CLASSES)])
        writer.writerows(stats)
    with (output / "intervals.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["video", "first", "last", "pairs"])
        for r in windows:
            writer.writerow([*frame_key(r[0]), frame_key(r[-1])[1], len(r)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=SPLITS / "rgbt3m_official_val")
    args = parser.parse_args()
    generate(args.data_root, args.output)
