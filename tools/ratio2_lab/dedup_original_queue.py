"""Audit and remove duplicate work from the original four-card queue."""
import argparse
import json
import os
import re
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path

from tools.ratio2_lab.catalog import BY_NUMBER
from tools.ratio2_lab.night_queue import (
    ZONE, acquire, completed_epochs, digest, read, recent_run, report, save,
)
from tools.ratio2_lab.pause_window import option, process_table, same_process

NIGHT8 = {49, 53, 46, 50, 47, 51, 48, 52}
NIGHT7 = {37, 45, 34, 38, 35, 32, 36}
DUPLICATES = NIGHT8 | NIGHT7
STOP_CARDS = (0, 1, 3)
SOURCE_FIELDS = ("catalog.py", "model.py", "fusion.py", "train.py", "evaluate.py")


def audit_group(root, number):
    batch = "ratio2_night8_QsxIaZ9i" if number in NIGHT8 else "ratio2_night7_20261212_2300"
    job = root.parent / batch / f"group_{number}"
    name = BY_NUMBER[str(number)].name
    state = read(job / "state.json", {})
    run = recent_run(job, name)
    if (state.get("status") != "done" or set(state.get("completed", [])) != {"train", "val", "test"}
            or completed_epochs(run, name) != 100):
        raise RuntimeError(f"Group {number} is not completely trained and evaluated.")
    best = Path(state["best"]).resolve(strict=True)
    if not best.is_relative_to(job.resolve()) or digest(best) != state.get("best_sha256"):
        raise RuntimeError(f"Group {number} best checkpoint failed verification.")
    receipt = {"number": number, "name": name, "best": str(best),
               "best_sha256": state["best_sha256"], "train_root": str(run)}
    for phase, count, split in (("val", 1200, "internal_val"), ("test", 3366, "official_test")):
        path = Path(state[phase + "_metrics"]).resolve(strict=True)
        metric = read(path, {})
        manifest = read(path.parent / "run_manifest.json", {})
        if (not path.is_relative_to(job.resolve())
                or (metric.get("group"), metric.get("images"), metric.get("split")) != (name, count, split)
                or manifest.get("weights_sha256") != state["best_sha256"]):
            raise RuntimeError(f"Group {number} {phase} did not pass complete-split/best-hash checks.")
        receipt[phase + "_metrics"] = str(path)
    previous = recent_run(root, name)
    if previous:
        old = read(previous / "run_manifest.json", {})
        new = read(run / "run_manifest.json", {})
        fields = ("number", "group", "kind", "changes", "reference",
                  "initialization", "start_tensor_sha256", "recipe")
        changed = [k for k in fields if old.get(k) != new.get(k)]
        changed += [k for k in SOURCE_FIELDS if old.get("lab_source_sha256", {}).get(k)
                    != new.get("lab_source_sha256", {}).get(k)]
        if changed:
            raise RuntimeError(f"Group {number} is not an identical configuration: {changed}")
    return receipt


def records():
    result = process_table()
    for pid in list(result):
        try:
            folder = Path(f"/proc/{pid}")
            result[pid]["ppid"] = int((folder / "stat").read_text().rsplit(")", 1)[1].split()[1])
            result[pid]["fd1"] = os.readlink(folder / "fd/1")
        except (OSError, ValueError, IndexError):
            result.pop(pid, None)
    return result


def queue_parent(record, root, gpu):
    scripts = {str(root / "run.sh"), str(root / "recover_gpu23.sh")}
    args = record["args"]
    return (bool(args) and Path(args[0]).name == "bash"
            and any(a in scripts for a in args[1:])
            and record.get("fd1") == str(root / f"train_gpu{gpu}.log"))


def descendants(table, parents):
    selected = set(parents)
    while True:
        more = {pid for pid, r in table.items() if r["ppid"] in selected}
        if more <= selected:
            return selected
        selected |= more


def layout(root, table):
    branches = {}
    for gpu in range(4):
        found = [r for r in table.values() if queue_parent(r, root, gpu)]
        if len(found) > 1:
            raise RuntimeError(f"Multiple queue parents for card {gpu}; refusing arbitrary selection.")
        branches[gpu] = found
    for gpu in STOP_CARDS:
        ids = descendants(table, [r["pid"] for r in branches[gpu]])
        active = {option(table[p], "--group") for p in ids if option(table[p], "--group")}
        if any(int(n) not in DUPLICATES for n in active):
            raise RuntimeError(f"Card {gpu} includes unverified work: {active}")
    protected = descendants(table, [r["pid"] for r in branches[2]])
    active = {option(table[p], "--group") for p in protected if option(table[p], "--group")}
    if active - {"31"}:
        raise RuntimeError(f"Card 2 changed to {active}; inspect it again before applying.")
    return branches


def send(identity, action):
    current = records().get(identity["pid"])
    if not same_process(identity, current):
        return False
    try:
        os.kill(identity["pid"], action)
        return True
    except ProcessLookupError:
        return False


def stop_verified_branches(root, branches):
    frozen = {}
    parents = [r for gpu in STOP_CARDS for r in branches[gpu]]
    try:
        for identity in parents:
            if send(identity, signal.SIGSTOP):
                frozen[identity["pid"]] = identity
        for _ in range(10):
            table = records()
            protected_roots = [p for p, r in table.items() if queue_parent(r, root, 2)]
            protected = descendants(table, protected_roots)
            selected = descendants(table, frozen)
            if selected & protected:
                raise RuntimeError("Protected card-2 branch overlaps stop targets.")
            added = False
            for pid in sorted(selected):
                if pid not in frozen and pid in table and send(table[pid], signal.SIGSTOP):
                    frozen[pid] = table[pid]
                    added = True
            if not added:
                break
        else:
            raise RuntimeError("Process tree kept growing; no processes were terminated.")
        # Kill individual PIDs: cards 2 and 3 share a process group.
        for identity in frozen.values():
            send(identity, signal.SIGTERM)
        for identity in frozen.values():
            send(identity, signal.SIGCONT)
    except BaseException:
        for identity in frozen.values():
            send(identity, signal.SIGCONT)
        raise
    deadline = time.monotonic() + 20
    while True:
        table = records()
        remaining = [r for r in frozen.values() if same_process(r, table.get(r["pid"]))]
        if not remaining:
            return len(frozen)
        if time.monotonic() >= deadline:
            for identity in remaining:
                send(identity, signal.SIGKILL)
            deadline = time.monotonic() + 20
        time.sleep(0.2)


def prune_script(text):
    pattern = re.compile(r"^(run_queue train_gpu[0-3] [0-3] train)((?: [0-9]+)+)(?= >)", re.M)

    def replace(match):
        keep = [n for n in match[2].split() if int(n) not in DUPLICATES]
        return match[1] + "".join(" " + n for n in keep)

    return pattern.sub(replace, text)


def register_gpu2_skips(root, receipts):
    log = root / "train_gpu2.log"
    text = log.read_text(errors="replace")
    registered = False
    with log.open("a") as handle:
        for number in (35, 47, 51):
            marker = f"DEDUP_SOURCE_{number} "
            if marker in text:
                continue
            r = receipts[number]
            registered = True
            # Existing recovery loop uses this completion phrase to skip future groups.
            handle.write(f"[{datetime.now(ZONE).isoformat()}] {marker}组{number}全部完成"
                         f"（复用已完成实验）; best={r['best']}; best_sha256={r['best_sha256']}"
                         f"; val={r['val_metrics']}; test={r['test_metrics']}\n")
        if registered:
            handle.write(f"[{datetime.now(ZONE).isoformat()}] 去重登记完成：卡2继续当前组31，保留训练及val/test流程。\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    lock = acquire(root / "dedup.lock") if args.apply else None
    try:
        receipts = {n: audit_group(root, n) for n in sorted(DUPLICATES)}
        branches = layout(root, records())
        for gpu in range(4):
            report(f"Card {gpu}, queue parent PIDs: {[r['pid'] for r in branches[gpu]]}")
        report("All 15 duplicate configurations passed 100-epoch, best, val and test checks.")
        report("Stop original cards 0/1/3; keep card 2 group 31; skip its completed 35/47/51.")
        if not args.apply:
            report("CHECK ONLY: no signals or files changed. Use --apply to execute.")
            return
        stamp = datetime.now(ZONE).strftime("%Y%m%d_%H%M%S_%f")
        for name in ("run.sh", "recover_gpu23.sh"):
            path = root / name
            old = path.read_text()
            new = prune_script(old)
            if old != new:
                shutil.copy2(path, root / f"{name}.before_dedup_{stamp}")
                temporary = root / f"{name}.dedup_tmp"
                temporary.write_text(new)
                temporary.chmod(path.stat().st_mode)
                temporary.replace(path)
        save(root / "deduplicated_completed.json", {
            "updated_at": datetime.now(ZONE).isoformat(), "experiments": list(receipts.values()),
        })
        save(root / "queue_remaining.json", {
            "updated_at": datetime.now(ZONE).isoformat(),
            "train_gpu0": [], "train_gpu1": [], "train_gpu2": [31], "train_gpu3": [],
            "completed_elsewhere": sorted(DUPLICATES),
            "retained_group31_stages": ["train", "best", "val", "test"],
        })
        register_gpu2_skips(root, receipts)
        count = stop_verified_branches(root, branches)
        for gpu in STOP_CARDS:
            with (root / f"train_gpu{gpu}.log").open("a") as handle:
                handle.write(f"[{datetime.now(ZONE).isoformat()}] 去重停止：卡{gpu}后续实验已在独立批次完成；不再排队。\n")
        report(f"Stopped {count} verified branch processes. Card 2 remains untouched.")
        report(f"Clean remaining queue: {root / 'queue_remaining.json'}")
        report("Original weights and raw logs retained; completed references appear once per group.")
    finally:
        if lock:
            lock.close()


if __name__ == "__main__":
    main()
