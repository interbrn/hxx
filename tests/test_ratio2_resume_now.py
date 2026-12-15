"""Immediate resume tests never send real process signals or launch training."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.ratio2_lab import resume_now as immediate
from tools.ratio2_lab.night_queue import PLAN, read, save


def batch(root, status="paused"):
    save(root / "schedule.json", {"jobs": [{"gpu": g, "number": n} for g, n in PLAN]})
    save(root / "pause_window.json", {"status": status, "resume": "2026-12-12T23:00:00+08:00"})


def process(pid, root, module="tools.ratio2_lab.pause_window", start="42"):
    return {"pid": pid, "start": start, "args": ["python", "-m", module, "--root", str(root)]}


def test_early_resume_cancels_only_matching_controller(tmp_path, monkeypatch):
    batch(tmp_path)
    controller = process(10, tmp_path)
    other = process(20, tmp_path / "other")
    table = {10: controller, 20: other}
    killed = []
    resumes = []

    def kill(pid, sig):
        killed.append(pid)
        table.pop(pid)

    monkeypatch.setattr(immediate, "process_table", lambda: dict(table))
    monkeypatch.setattr(immediate.os, "kill", kill)
    monkeypatch.setattr(immediate, "restart_batch", lambda *args: resumes.append(args))
    immediate.resume_now(tmp_path)
    assert killed == [10] and 20 in table
    assert resumes[0][0] == tmp_path
    state = read(tmp_path / "pause_window.json", {})
    assert state["resume_mode"] == "immediate"
    assert state["resume"] == "2026-12-12T23:00:00+08:00"


def test_no_signal_while_pause_is_unfinished(tmp_path, monkeypatch):
    batch(tmp_path, "finishing_current_epoch")
    monkeypatch.setattr(immediate.os, "kill", lambda *args: pytest.fail("unexpected signal"))
    monkeypatch.setattr(immediate, "restart_batch", lambda *args: pytest.fail("unexpected start"))
    with pytest.raises(RuntimeError, match="not fully paused"):
        immediate.resume_now(tmp_path)


def test_reused_pid_is_never_signalled(tmp_path, monkeypatch):
    batch(tmp_path)
    initial = process(10, tmp_path)
    reused = process(10, tmp_path / "other", start="99")
    tables = iter(({10: initial}, {10: reused}, {10: reused}))
    monkeypatch.setattr(immediate, "process_table", lambda: next(tables))
    monkeypatch.setattr(immediate.os, "kill", lambda *args: pytest.fail("reused PID signalled"))
    calls = []
    monkeypatch.setattr(immediate, "restart_batch", lambda *args: calls.append(args))
    immediate.resume_now(tmp_path)
    assert len(calls) == 1


def test_previously_resumed_batch_is_accepted(tmp_path, monkeypatch):
    batch(tmp_path, "resumed")
    monkeypatch.setattr(immediate, "process_table", lambda: {})
    calls = []
    monkeypatch.setattr(immediate, "restart_batch", lambda *args: calls.append(args))
    immediate.resume_now(tmp_path)
    assert len(calls) == 1
