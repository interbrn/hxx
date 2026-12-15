import csv
from collections import Counter
from pathlib import Path

from tools.make_temporal_splits import SPLITS, frame_key, partition


def test_temporal_partitions_and_buffers():
    original = {k: (SPLITS / "rgbt3m" / f"{k}.txt").read_text().splitlines() for k in ("train", "val")}
    folder = SPLITS / "rgbt3m_temporal"
    roles = {k: (folder / f"{k}.txt").read_text().splitlines() for k in ("train", "val", "test", "gap")}
    with (folder / "intervals.csv").open() as file:
        intervals = [list(map(int, row)) for row in list(csv.reader(file))[1:]]
    assert (roles, intervals) == partition(original)
    assert [len(rows) for rows in roles.values()] == [6518, 2799, 1713, 190]
    all_paths = [f"{k}/{s}" for k, stems in original.items() for s in stems]
    assert Counter(p for rows in roles.values() for p in rows) == Counter(all_paths)
    assert len({Path(p).stem for p in all_paths}) == 11220
    for k in original:
        retained = set(roles[k])
        assert roles[k] == [f"{k}/{s}" for s in original[k] if f"{k}/{s}" in retained]
    assert sum(p.startswith("val/") for p in roles["test"]) == 517
    assert sum(p.startswith("val/") for p in roles["gap"]) == 50

    by_frame = {frame_key(Path(p).stem): p for p in all_paths}
    totals = Counter()
    expected_test, expected_gap = [], []
    for v, first, last, count, train, val, left, left_end, right, right_end in intervals:
        ids = sorted(i for video, i in by_frame if video == v)
        i, j = ids.index(first), ids.index(last) + 1
        assert j - i == count == train + val
        assert [ids[i-5], ids[i-1], ids[j], ids[j+4]] == [left, left_end, right, right_end]
        assert all(b - a in (1, 2) for a, b in zip(ids[i:j-1], ids[i+1:j]))
        segment = [by_frame[v, f] for f in ids[i:j]]
        assert sum(p.startswith("val/") for p in segment) == val > 0
        expected_test.extend(segment)
        expected_gap.extend(by_frame[v, f] for f in ids[i-5:i] + ids[j:j+5])
        totals[v] += count
    assert totals == {1: 249, 2: 139, 3: 420, 4: 358, 5: 252, 8: 59, 9: 114, 10: 122}
    assert all(2 <= n <= 3 for n in Counter(r[0] for r in intervals).values())
    assert roles["test"] == expected_test
    assert roles["gap"] == expected_gap
