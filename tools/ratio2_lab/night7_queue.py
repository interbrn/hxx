"""Seven shared-GPU night jobs, with hourly logs and persistent stage retries."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from tools.ratio2_lab.catalog import BY_NUMBER


ROOT = Path(__file__).resolve().parents[2]
ZONE = ZoneInfo("Asia/Shanghai")
PLAN = ((0, 37), (1, 45), (1, 34), (2, 38), (2, 35), (3, 32), (3, 36))
RETRY_SECONDS = 300
REPORT_SECONDS = 3600


def stamp():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def report(message):
    print(f"[{stamp()}] {message}", flush=True)


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def acquire(path):
    handle = path.open("a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def recent_run(job, name):
    folders = list((job / "results" / name).glob("train_*"))
    return max(folders, key=lambda p: p.stat().st_mtime) if folders else None


def completed_epochs(run, name):
    if run is None:
        return 0
    path = run / name / "results.csv"
    if not path.is_file():
        return 0
    epochs = []
    try:
        with path.open() as handle:
            for row in csv.DictReader(handle):
                try:
                    epochs.append(int(float(row["epoch"])))
                except (ValueError, TypeError, KeyError):
                    continue
    except OSError:
        pass
    return max(epochs, default=0)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def produced_path(log, marker, job):
    paths = [line[len(marker):].strip() for line in log.read_text(errors="replace").splitlines()
             if line.startswith(marker)]
    if not paths:
        raise ValueError(f"No {marker} output in {log}")
    path = Path(paths[-1]).resolve(strict=True)
    if not path.is_relative_to((job / "results").resolve()) or path.stat().st_size == 0:
        raise ValueError("Output is outside this job or empty.")
    return path


class Job:
    def __init__(self, root, number, gpu_uuid):
        self.exp = BY_NUMBER[str(number)]
        self.number = number
        self.gpu_uuid = gpu_uuid
        self.path = root / f"group_{number}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = acquire(self.path / "worker.lock")
        self.state_file = self.path / "state.json"
        self.state = read(self.state_file, {"completed": [], "attempts": {}})

    def update(self, **values):
        self.state.update(values, updated_at=stamp())
        save(self.state_file, self.state)

    def command(self, *arguments):
        return [sys.executable, "-u", "-m", "tools.ratio2_lab",
                "--group", str(self.number), "--gpu-uuid", self.gpu_uuid,
                "--allow-shared-gpu", "--output-root", str(self.path / "results"), *arguments]

    def train_command(self):
        run = recent_run(self.path, self.exp.name)
        if run is None:
            return self.command("--train", "--epochs", "100")
        self.update(train_root=str(run))
        checkpoint = run / self.exp.name / "weights/last.pt"
        if checkpoint.is_file() and checkpoint.stat().st_size:
            return [sys.executable, "-u", "-m", "tools.ratio2_lab.night_resume",
                    "--group", str(self.number), "--checkpoint", str(checkpoint),
                    "--gpu-uuid", self.gpu_uuid]
        if completed_epochs(run, self.exp.name):
            raise RuntimeError("Epoch records exist; waiting for a readable last.pt before resuming.")
        return self.command("--train", "--epochs", "100")

    def best(self):
        checkpoint = Path(self.state["best"]).resolve(strict=True)
        if digest(checkpoint) != self.state["best_sha256"]:
            raise ValueError("The selected best checkpoint changed after training.")
        return checkpoint

    def validate_stage(self, stage, log):
        if stage == "train":
            checkpoint = produced_path(log, "Best: ", self.path)
            self.update(best=str(checkpoint), best_sha256=digest(checkpoint))
            return
        metric_path = produced_path(log, "Metrics: ", self.path)
        metric = read(metric_path, {})
        label, count = ("internal_val", 1200) if stage == "val" else ("official_test", 3366)
        if (metric.get("group"), metric.get("split"), metric.get("images")) != (self.exp.name, label, count):
            raise ValueError("Metrics do not cover the requested complete split.")
        receipt = read(metric_path.parent / "run_manifest.json", {})
        if receipt.get("weights_sha256") != self.state["best_sha256"]:
            raise ValueError("Evaluation did not use this job's selected best checkpoint.")
        self.state[f"{stage}_metrics"] = str(metric_path)

    def step(self, stage):
        if stage in self.state["completed"]:
            return
        while True:
            attempts = self.state["attempts"]
            attempts[stage] = attempts.get(stage, 0) + 1
            log = self.path / f"{stage}_{attempts[stage]:04d}.log"
            self.update(stage=stage, status="running", last_log=str(log))
            try:
                command = self.train_command() if stage == "train" else self.command(
                    "--eval", "--weights", str(self.best()), "--split", stage)
                report(f"group {self.number} {stage}, attempt {attempts[stage]}, log {log}")
                with log.open("w") as handle:
                    process = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
                if process.returncode != 0:
                    raise RuntimeError(f"Command exited {process.returncode}. See {log}")
                self.validate_stage(stage, log)
                self.state["completed"].append(stage)
                self.update(status="complete")
                report(f"group {self.number} {stage} complete")
                return
            except Exception as error:
                self.update(status="waiting_retry", error=str(error))
                report(f"group {self.number}: {error}; retry in {RETRY_SECONDS} seconds")
                time.sleep(RETRY_SECONDS)

    def run(self):
        for stage in ("train", "val", "test"):
            self.step(stage)
        self.update(stage="done", status="done")
        report(f"group {self.number}: train, val and test complete")


def snapshot(root):
    lines = []
    for gpu, number in PLAN:
        job = root / f"group_{number}"
        state = read(job / "state.json", {})
        name = BY_NUMBER[str(number)].name
        run = recent_run(job, name)
        epochs = completed_epochs(run, name)
        line = f"GPU {gpu}, group {number}, {epochs}/100, {state.get('stage', 'pending')}, {state.get('status', 'pending')}"
        if state.get("status") == "waiting_retry":
            line += f", {state.get('error', '')}"
        lines.append(line)
    for line in lines:
        report(line)
    return lines


def launch_worker(root, gpu, number, gpu_uuid):
    job = root / f"group_{number}"
    job.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", "tools.ratio2_lab.night7_queue",
               "--root", str(root), "--worker", str(number), "--gpu-uuid", gpu_uuid]
    with (job / "worker.log").open("a") as handle:
        process = subprocess.Popen(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    save(job / "process.json", {"pid": process.pid, "gpu": gpu, "gpu_uuid": gpu_uuid, "number": number})
    return process


def supervise(root, target):
    lock = acquire(root / "scheduler.lock")
    report(f"Night scheduler PID {os.getpid()}, target {target.isoformat()}, root {root}")
    save(root / "scheduler.json", {"pid": os.getpid(), "target": target.isoformat()})
    stopping = False

    def stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    next_report = 0
    while not stopping and datetime.now(ZONE) < target:
        current = time.monotonic()
        if current >= next_report:
            remaining = int((target - datetime.now(ZONE)).total_seconds())
            report(f"Waiting for {target.isoformat()}, {remaining // 3600}h {(remaining % 3600) // 60}m remaining")
            next_report = current + REPORT_SECONDS
        time.sleep(min(60, max(1, (target - datetime.now(ZONE)).total_seconds())))
    if stopping:
        return

    uuids = {}
    while not stopping and len(uuids) != 4:
        try:
            for gpu in range(4):
                uuids[gpu] = subprocess.check_output(
                    ["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                    text=True, stderr=subprocess.STDOUT).strip()
            if any(not uuid.startswith("GPU-") for uuid in uuids.values()) or len(set(uuids.values())) != 4:
                raise ValueError("Expected four distinct physical GPU UUIDs.")
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            uuids.clear()
            report(f"Waiting for GPU driver: {error}")
            time.sleep(RETRY_SECONDS)
    if stopping:
        return

    save(root / "schedule.json", {
        "target_beijing": target.isoformat(), "started_at": stamp(), "gpu_uuids": uuids,
        "jobs": [{"gpu": gpu, "number": num} for gpu, num in PLAN],
        "epochs": 100, "evaluation": ["val", "test"], "shared_gpu": True,
    })
    workers = {}
    retry_after = {}
    try:
        next_report = 0
        while not stopping:
            current = time.monotonic()
            if current >= next_report:
                snapshot(root)
                next_report = current + REPORT_SECONDS
            finished = 0
            for gpu, number in PLAN:
                process = workers.get(number)
                if process is not None:
                    code = process.poll()
                    if code is None:
                        continue
                    state = read(root / f"group_{number}/state.json", {})
                    if code == 0 and state.get("status") == "done":
                        finished += 1
                        continue
                    retry_after.setdefault(number, current + RETRY_SECONDS)
                if current < retry_after.get(number, 0):
                    continue
                try:
                    workers[number] = launch_worker(root, gpu, number, uuids[gpu])
                    retry_after.pop(number, None)
                except OSError as error:
                    report(f"Waiting to launch group {number}: {error}")
                    retry_after[number] = current + RETRY_SECONDS
            if finished == len(PLAN):
                snapshot(root)
                report("All seven night jobs completed")
                return
            time.sleep(30)
    finally:
        if stopping:
            for process in workers.values():
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            report("Night scheduler stopped by user; progress retained.")
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--start", default="2026-12-12 23:00")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check plan without starting jobs")
    parser.add_argument("--worker", type=int, choices=[n for _, n in PLAN])
    parser.add_argument("--gpu-uuid")
    args = parser.parse_args()
    if args.check:
        target = datetime.fromisoformat(args.start).replace(tzinfo=ZONE)
        if len({n for _, n in PLAN}) != 7 or any(BY_NUMBER[str(n)].kind != "train" for _, n in PLAN):
            raise ValueError("Invalid seven-job plan.")
        report(f"Checked seven-job target: {target.isoformat()}")
        for gpu, number in PLAN:
            report(f"GPU {gpu}, group {number}: {BY_NUMBER[str(number)].name}; 100 epochs, best/val/test")
        return
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.status:
        snapshot(root)
        return
    if args.worker:
        if not args.gpu_uuid:
            parser.error("A worker requires its assigned --gpu-uuid.")
        Job(root, args.worker, args.gpu_uuid).run()
        return
    target = datetime.fromisoformat(args.start).replace(tzinfo=ZONE)
    if len({n for _, n in PLAN}) != 7 or any(BY_NUMBER[str(n)].kind != "train" for _, n in PLAN):
        raise ValueError("Invalid seven-job plan.")
    supervise(root, target)


if __name__ == "__main__":
    main()
