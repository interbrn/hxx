"""Save-and-exit pause window for one running eight-job night batch."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

from tools.ratio2_lab.night_queue import (
    ROOT, ZONE, PLAN, acquire, completed_epochs, read, recent_run, report, save,
)
from tools.ratio2_lab.catalog import BY_NUMBER


def process_table():
    records = {}
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():
            continue
        try:
            if folder.stat().st_uid != os.getuid():
                continue
            tail = (folder / "stat").read_text().rsplit(")", 1)[1].split()
            if tail[0] == "Z":
                continue
            args = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
            records[int(folder.name)] = {
                "pid": int(folder.name), "pgid": int(tail[2]), "state": tail[0],
                "start": tail[19], "args": args,
            }
        except (OSError, ValueError, IndexError):
            continue
    return records


def option(record, name):
    args = record["args"]
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None


def scheduler_matches(record, root):
    path = option(record, "--root")
    return (
        option(record, "-m") == "tools.ratio2_lab.night_queue"
        and option(record, "--worker") is None
        and path is not None and Path(path).resolve() == root
    )


def worker_matches(record, root, number):
    path = option(record, "--root")
    return (
        option(record, "-m") == "tools.ratio2_lab.night_queue"
        and option(record, "--worker") == str(number)
        and path is not None and Path(path).resolve() == root
        and record["pid"] == record["pgid"]
    )


def same_process(identity, current):
    return (current is not None and identity["pid"] == current["pid"]
            and identity["start"] == current["start"])


def signal_scheduler(identity, root, action):
    current = process_table().get(identity["pid"])
    if same_process(identity, current) and scheduler_matches(current, root):
        try:
            os.kill(identity["pid"], action)
            return True
        except ProcessLookupError:
            pass
    return False


def signal_worker(identity, root, number, action):
    current = process_table().get(identity["pid"])
    if same_process(identity, current) and worker_matches(current, root, number):
        try:
            os.killpg(identity["pgid"], action)
            return True
        except ProcessLookupError:
            pass
    return False


def checkpoint_complete(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except (OSError, zipfile.BadZipFile, EOFError):
        return False


def ready_to_pause(root, number, requested_at):
    job = root / f"group_{number}"
    state = read(job / "state.json", {})
    if state.get("stage") != "train" or state.get("status") == "waiting_retry":
        return True
    name = BY_NUMBER[str(number)].name
    run = recent_run(job, name)
    if run is None:
        return False
    folder = run / name / "weights"
    last, best = folder / "last.pt", folder / "best.pt"
    if not checkpoint_complete(last) or not checkpoint_complete(best):
        return False
    return completed_epochs(run, name) >= 100 or last.stat().st_mtime >= requested_at


def find_scheduler(root, records):
    candidates = [record for record in records.values() if scheduler_matches(record, root)]
    if len(candidates) > 1:
        raise RuntimeError("More than one matching scheduler; refusing to select an arbitrary PID.")
    return candidates[0] if candidates else None


def stop_saved_worker(identity, root, number, requested_at):
    if not signal_worker(identity, root, number, signal.SIGSTOP):
        return False
    members = []
    for _ in range(40):
        records = process_table()
        if not same_process(identity, records.get(identity["pid"])):
            return False
        members = [r for r in records.values() if r["pgid"] == identity["pgid"]]
        if members and all(r["state"] in ("T", "t") for r in members):
            break
        time.sleep(0.05)
    else:
        signal_worker(identity, root, number, signal.SIGCONT)
        return False
    # Verify complete checkpoint ZIPs again while the whole worker group is frozen.
    if not ready_to_pause(root, number, requested_at):
        signal_worker(identity, root, number, signal.SIGCONT)
        return False
    signal_worker(identity, root, number, signal.SIGTERM)
    signal_worker(identity, root, number, signal.SIGCONT)
    return members


def wait_until(target, label):
    next_report = 0
    while datetime.now(ZONE) < target:
        if time.monotonic() >= next_report:
            report(f"{label}: {target.isoformat()}")
            next_report = time.monotonic() + 3600
        time.sleep(min(30, max(1, (target - datetime.now(ZONE)).total_seconds())))


def pause_batch(root, state, status_file):
    records = process_table()
    scheduler = find_scheduler(root, records)
    if scheduler:
        frozen = signal_scheduler(scheduler, root, signal.SIGSTOP)
        if not frozen and same_process(scheduler, process_table().get(scheduler["pid"])):
            raise RuntimeError("Cannot freeze this batch supervisor; no workers were stopped.")
    stopped_members = []
    requested = time.time()
    state.update(status="finishing_current_epoch", pause_requested_at=requested, stopped={})
    save(status_file, state)
    pending = {number for _, number in PLAN}
    next_report = 0
    while pending:
        records = process_table()
        for number in sorted(pending.copy()):
            job_state = read(root / f"group_{number}/state.json", {})
            workers = [r for r in records.values() if worker_matches(r, root, number)]
            if len(workers) > 1:
                raise RuntimeError(f"More than one worker for group {number}.")
            if not workers:
                state["stopped"][str(number)] = job_state.get("status", "not_running")
                pending.remove(number)
            elif ready_to_pause(root, number, requested):
                identity = workers[0]
                members = stop_saved_worker(identity, root, number, requested)
                if members:
                    stopped_members.extend(members)
                    state["stopped"][str(number)] = "saved_and_stopped"
                    pending.remove(number)
                    report(f"Group {number}: checkpoint complete, stopping worker to release GPU memory")
            save(status_file, state)
        if pending:
            if time.monotonic() >= next_report:
                report(f"Waiting for current epoch/checkpoint: {sorted(pending)}")
                next_report = time.monotonic() + 60
            time.sleep(3)

    # Track every frozen group member, including dataloader children, by PID + start time.
    # The worker leader can exit before its children; never depend only on that leader.
    end = time.monotonic() + 30
    while True:
        records = process_table()
        remaining = [r for r in stopped_members if same_process(r, records.get(r["pid"]))]
        if not remaining:
            break
        if time.monotonic() >= end:
            for record in remaining:
                current = process_table().get(record["pid"])
                if same_process(record, current):
                    try:
                        os.kill(record["pid"], signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            end = time.monotonic() + 30
        time.sleep(1)

    if scheduler:
        signal_scheduler(scheduler, root, signal.SIGTERM)
        signal_scheduler(scheduler, root, signal.SIGCONT)
        while same_process(scheduler, process_table().get(scheduler["pid"])):
            time.sleep(1)
    state.update(status="paused", paused_at=datetime.now(ZONE).isoformat())
    save(status_file, state)
    report("Eight-job batch paused; checkpoint progress retained")


def restart_batch(root, state, status_file, resume_at):
    if all(read(root / f"group_{n}/state.json", {}).get("status") == "done" for _, n in PLAN):
        state.update(status="all_completed")
        save(status_file, state)
        report("All eight jobs completed before resume time")
        return
    while True:
        existing = find_scheduler(root, process_table())
        if existing:
            state.update(status="resumed", scheduler_pid=existing["pid"])
            save(status_file, state)
            report(f"Eight-job scheduler active, PID {existing['pid']}")
            return
        command = [sys.executable, "-u", "-m", "tools.ratio2_lab.night_queue", "--root", str(root),
                   "--start", resume_at.strftime("%Y-%m-%d %H:%M:%S")]
        with (root / "scheduler.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(20):
            if process.poll() is not None:
                break
            found = find_scheduler(root, process_table())
            if found and found["pid"] == process.pid:
                state.update(status="resumed", scheduler_pid=process.pid)
                save(status_file, state)
                report(f"Eight-job batch resumed, PID {process.pid}")
                return
            time.sleep(1)
        if process.poll() is None:
            process.wait()
        report("Scheduler unavailable; retrying in 60 seconds")
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pause", required=True, help="Beijing YYYY-MM-DD HH:MM")
    parser.add_argument("--resume", required=True, help="Beijing YYYY-MM-DD HH:MM")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    pause_at = datetime.fromisoformat(args.pause).replace(tzinfo=ZONE)
    resume_at = datetime.fromisoformat(args.resume).replace(tzinfo=ZONE)
    if resume_at <= pause_at:
        parser.error("Resume time must be later than pause time.")
    if not (root / "schedule.json").is_file():
        parser.error("Select an existing eight-job night batch.")
    plan = read(root / "schedule.json", {}).get("jobs")
    if plan != [{"gpu": gpu, "number": n} for gpu, n in PLAN]:
        parser.error("The batch does not match the requested eight groups.")
    records = process_table()
    scheduler = find_scheduler(root, records)
    report(f"Batch {root}; pause {pause_at.isoformat()}, resume {resume_at.isoformat()}")
    report(f"Matching scheduler: {scheduler['pid'] if scheduler else 'none'}")
    if args.check:
        for gpu, n in PLAN:
            workers = [r["pid"] for r in records.values() if worker_matches(r, root, n)]
            report(f"GPU {gpu}, group {n}, workers {workers}")
        return
    lock = acquire(root / "pause_window.lock")
    status_file = root / "pause_window.json"
    state = read(status_file, {})
    schedule = {"pause": pause_at.isoformat(), "resume": resume_at.isoformat()}
    if state and any(state.get(k) != v for k, v in schedule.items()):
        parser.error("This batch already has a different pause window.")
    if not state:
        state = {**schedule, "status": "armed", "controller_pid": os.getpid()}
        save(status_file, state)
    if state["status"] in ("resumed", "all_completed"):
        report("Pause window already completed")
        return
    if state["status"] != "paused":
        wait_until(pause_at, "Waiting to finish current epoch and pause")
        pause_batch(root, state, status_file)
    wait_until(resume_at, "Paused, waiting to resume")
    restart_batch(root, state, status_file, resume_at)
    lock.close()


if __name__ == "__main__":
    main()
