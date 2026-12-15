"""Resume one saved eight-job batch now, cancelling its pending pause controller."""
import argparse
import os
import signal
import time
from datetime import datetime
from pathlib import Path

from tools.ratio2_lab.night_queue import PLAN, ZONE, acquire, read, report, save
from tools.ratio2_lab.pause_window import (
    option, process_table, restart_batch, same_process,
)


def controller_matches(record, root):
    path = option(record, "--root")
    return (option(record, "-m") == "tools.ratio2_lab.pause_window"
            and path is not None and Path(path).resolve() == root)


def resume_now(root):
    root = root.resolve(strict=True)
    plan = read(root / "schedule.json", {}).get("jobs")
    if plan != [{"gpu": gpu, "number": n} for gpu, n in PLAN]:
        raise RuntimeError("This is not the expected eight-job batch.")
    status_file = root / "pause_window.json"
    state = read(status_file, {})
    if state.get("status") not in ("paused", "resumed", "all_completed"):
        raise RuntimeError("The batch is not fully paused. No processes were changed.")
    controllers = [r for r in process_table().values() if controller_matches(r, root)]
    if len(controllers) > 1:
        raise RuntimeError("Multiple controllers found; no processes were changed.")
    for identity in controllers:
        current = process_table().get(identity["pid"])
        if same_process(identity, current) and controller_matches(current, root):
            try:
                os.kill(identity["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
            report(f"Cancelled scheduled resume controller PID {identity['pid']}")
        deadline = time.monotonic() + 10
        while same_process(identity, process_table().get(identity["pid"])):
            if time.monotonic() >= deadline:
                raise RuntimeError("Controller has not exited; refusing a duplicate resume.")
            time.sleep(0.1)
    # Serializes repeated immediate-resume commands with the normal controller.
    lock = acquire(root / "pause_window.lock")
    try:
        state = read(status_file, {})
        if state.get("status") not in ("paused", "resumed", "all_completed"):
            raise RuntimeError("Pause status changed; inspect the batch before retrying.")
        now = datetime.now(ZONE)
        state["resume_requested_at"] = now.isoformat()
        state["resume_mode"] = "immediate"
        save(status_file, state)
        restart_batch(root, state, status_file, now)
    finally:
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    resume_now(args.root)


if __name__ == "__main__":
    main()
