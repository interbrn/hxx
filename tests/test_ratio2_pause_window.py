"""Pause controller checks mock every signal and never touch live training."""
import os
import signal
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.ratio2_lab import pause_window as window


def record(pid=123, root=Path("/tmp/night"), number=None, start="42", pgid=None):
    args = ["python", "-u", "-m", "tools.ratio2_lab.night_queue", "--root", str(root)]
    if number is not None:
        args += ["--worker", str(number)]
    return {"pid": pid, "pgid": pid if pgid is None else pgid,
            "state": "T", "start": start, "args": args}


def test_scope_and_pid_reuse(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    identity = record(root=root, number=49)
    assert window.worker_matches(identity, root, 49)
    assert not window.worker_matches(identity, root, 53)
    assert not window.worker_matches(identity, root / "different_batch", 49)
    assert not window.scheduler_matches(identity, root)
    assert window.scheduler_matches(record(root=root), root)
    changed = {**identity, "start": "reused"}
    monkeypatch.setattr(window, "process_table", lambda: {123: changed})
    calls = []
    monkeypatch.setattr(window.os, "killpg", lambda *args: calls.append(args))
    assert not window.signal_worker(identity, root, 49, signal.SIGTERM)
    assert calls == []


def test_scheduler_signal_uses_pid_not_process_group(tmp_path, monkeypatch):
    identity = record(root=tmp_path, pgid=999)
    calls = []
    monkeypatch.setattr(window, "process_table", lambda: {123: identity})
    monkeypatch.setattr(window.os, "kill", lambda *args: calls.append(("pid", *args)))
    monkeypatch.setattr(window.os, "killpg", lambda *args: calls.append(("group", *args)))
    assert window.signal_scheduler(identity, tmp_path, signal.SIGSTOP)
    assert calls == [("pid", 123, signal.SIGSTOP)]


def checkpoint(path):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("checkpoint/data.pkl", b"mock checkpoint data")


def test_waits_for_new_complete_checkpoint(tmp_path):
    number = 49
    name = window.BY_NUMBER[str(number)].name
    job = tmp_path / f"group_{number}"
    folder = job / "results" / name / "train_mock" / name
    (folder / "weights").mkdir(parents=True)
    window.save(job / "state.json", {"stage": "train", "status": "running"})
    (folder / "results.csv").write_text("epoch,time\n72,123\n")
    last, best = folder / "weights/last.pt", folder / "weights/best.pt"
    checkpoint(last)
    checkpoint(best)
    os.utime(last, (100, 100))
    assert not window.ready_to_pause(tmp_path, number, 200)
    os.utime(last, (300, 300))
    assert window.ready_to_pause(tmp_path, number, 200)
    last.write_bytes(last.read_bytes()[:-10])
    assert not window.ready_to_pause(tmp_path, number, 200)


@pytest.mark.parametrize("valid", [False, True])
def test_freeze_verify_then_terminate_group(tmp_path, monkeypatch, valid):
    leader = record(root=tmp_path, number=49)
    child = {**record(pid=124, root=tmp_path, pgid=123), "args": ["trainer-child"]}
    table = {123: leader, 124: child}
    calls = []
    monkeypatch.setattr(window, "process_table", lambda: table)
    monkeypatch.setattr(window, "signal_worker", lambda *args: calls.append(args[-1]) or True)
    monkeypatch.setattr(window, "ready_to_pause", lambda *args: valid)
    result = window.stop_saved_worker(leader, tmp_path, 49, 200)
    if valid:
        assert result == [leader, child]
        assert calls == [signal.SIGSTOP, signal.SIGTERM, signal.SIGCONT]
    else:
        assert result is False
        assert calls == [signal.SIGSTOP, signal.SIGCONT]


def test_pause_only_this_batch_and_keep_child_cleanup(tmp_path, monkeypatch):
    supervisor = record(pid=100, root=tmp_path, pgid=99)
    own = [record(pid=200+n, root=tmp_path, number=n) for _, n in window.PLAN]
    unrelated = record(pid=900, root=tmp_path / "original_queue", number=49)
    table = {r["pid"]: r for r in [supervisor, *own, unrelated]}
    clock = {"seconds": 0}
    killed = []
    for _, n in window.PLAN:
        job = tmp_path / f"group_{n}"
        job.mkdir()
        window.save(job / "state.json", {"stage": "train", "status": "running"})

    def stop_worker(identity, root, number, requested):
        table.pop(identity["pid"])
        child = {**identity, "pid": identity["pid"] + 1000, "args": ["dataloader-child"]}
        table[child["pid"]] = child
        return [identity, child]

    def kill(pid, action):
        killed.append((pid, action))
        table.pop(pid, None)

    def scheduler_signal(identity, root, action):
        if action == signal.SIGTERM:
            table.pop(identity["pid"], None)
        return True

    monkeypatch.setattr(window, "process_table", lambda: dict(table))
    monkeypatch.setattr(window, "ready_to_pause", lambda *args: True)
    monkeypatch.setattr(window, "stop_saved_worker", stop_worker)
    monkeypatch.setattr(window, "signal_scheduler", scheduler_signal)
    monkeypatch.setattr(window.time, "monotonic", lambda: clock["seconds"])
    monkeypatch.setattr(window.time, "sleep", lambda t: clock.update(seconds=clock["seconds"]+t))
    monkeypatch.setattr(window.os, "kill", kill)
    state = {}
    window.pause_batch(tmp_path, state, tmp_path / "pause_window.json")
    assert state["status"] == "paused"
    assert len(state["stopped"]) == 8
    assert len(killed) == 8
    assert 900 in table
    assert all(action == signal.SIGKILL for _, action in killed)


def test_resume_waits_until_23_and_reuses_same_batch(tmp_path, monkeypatch):
    start = datetime(2026, 12, 12, 14, 0, tzinfo=window.ZONE)
    target = start + timedelta(hours=9)
    clock = {"seconds": 0}
    table = {}
    launched = []

    class Clock:
        @classmethod
        def now(cls, zone):
            return start + timedelta(seconds=clock["seconds"])

    def launch(command, **kwargs):
        launched.append((clock["seconds"], command))
        table[888] = record(pid=888, root=tmp_path)
        return SimpleNamespace(pid=888, poll=lambda: None)

    monkeypatch.setattr(window, "datetime", Clock)
    monkeypatch.setattr(window.time, "monotonic", lambda: clock["seconds"])
    monkeypatch.setattr(window.time, "sleep", lambda t: clock.update(seconds=clock["seconds"]+t))
    monkeypatch.setattr(window, "process_table", lambda: table)
    monkeypatch.setattr(window.subprocess, "Popen", launch)
    state = {"status": "paused"}
    window.wait_until(target, "test")
    window.restart_batch(tmp_path, state, tmp_path / "pause_window.json", target)
    assert launched[0][0] == 9*3600
    command = launched[0][1]
    assert command[command.index("--root")+1] == str(tmp_path)
    assert state["status"] == "resumed"
    assert state["scheduler_pid"] == 888


def test_completed_jobs_are_not_restarted(tmp_path, monkeypatch):
    for _, n in window.PLAN:
        job = tmp_path / f"group_{n}"
        job.mkdir()
        window.save(job / "state.json", {"status": "done"})
    monkeypatch.setattr(window.subprocess, "Popen",
                        lambda *a, **kw: pytest.fail("No restart after all jobs completed"))
    state = {}
    window.restart_batch(tmp_path, state, tmp_path / "pause_window.json", datetime.now(window.ZONE))
    assert state["status"] == "all_completed"
