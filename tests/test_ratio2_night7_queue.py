"""Night dispatch checks use fake commands; no detector training is launched."""

from copy import deepcopy
from datetime import datetime, timedelta
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.ratio2_lab import night7_queue as night
from tools.ratio2_lab.night_resume import trim_csv


def test_seven_groups_and_physical_cards():
    assert night.PLAN == ((0, 37), (1, 45), (1, 34), (2, 38), (2, 35), (3, 32), (3, 36))
    assert len({n for _, n in night.PLAN}) == 7


def test_stage_retry_reuses_best_and_does_not_repeat_training(tmp_path, monkeypatch):
    job = night.Job(tmp_path, 37, "GPU-test")
    calls = []
    sleeps = []

    def execute(command, **kwargs):
        calls.append(command)
        log = kwargs["stdout"]
        if "--train" in command:
            assert command[command.index("--epochs") + 1] == "100"
            best = job.path / "results" / job.exp.name / "train_mock" / job.exp.name / "weights/best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"test checkpoint")
            log.write(f"Best: {best}\n")
        else:
            stage = command[command.index("--split") + 1]
            assert Path(command[command.index("--weights") + 1]) == job.best()
            if stage == "val" and sum("--split" in c for c in calls) == 1:
                return SimpleNamespace(returncode=1)
            folder = job.path / "results" / stage
            folder.mkdir(parents=True)
            path = folder / "metrics.json"
            label, count = ("internal_val", 1200) if stage == "val" else ("official_test", 3366)
            night.save(path, {"group": job.exp.name, "split": label, "images": count})
            night.save(folder / "run_manifest.json", {"weights_sha256": job.state["best_sha256"]})
            log.write(f"Metrics: {path}\n")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(night.subprocess, "run", execute)
    def retry_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > 2:
            raise RuntimeError(f"Unexpected repeated retry: {job.state.get('error')}")
    monkeypatch.setattr(night.time, "sleep", retry_sleep)
    job.run()
    assert len(calls) == 4 and sum("--train" in c for c in calls) == 1
    assert sleeps == [300]
    assert job.state["completed"] == ["train", "val", "test"]
    job.lock.close()
    again = night.Job(tmp_path, 37, "GPU-test")
    again.run()
    assert len(calls) == 4


def test_retry_selects_last_checkpoint(tmp_path):
    job = night.Job(tmp_path, 37, "GPU-test")
    assert "--train" in job.train_command()
    run = job.path / "results" / job.exp.name / "train_mock"
    folder = run / job.exp.name
    (folder / "weights").mkdir(parents=True)
    (folder / "results.csv").write_text("epoch,time\n2,20\n")
    with pytest.raises(RuntimeError, match="last.pt"):
        job.train_command()
    checkpoint = folder / "weights/last.pt"
    checkpoint.write_bytes(b"test")
    command = job.train_command()
    assert "tools.ratio2_lab.night_resume" in command
    assert command[command.index("--checkpoint") + 1] == str(checkpoint)


def test_wait_and_launch_only_at_target(tmp_path, monkeypatch):
    start = datetime(2026, 12, 11, 23, 0, tzinfo=night.ZONE)
    clock = {"seconds": 0}
    launches = []

    class Clock:
        @classmethod
        def now(cls, zone):
            return start + timedelta(seconds=clock["seconds"])

    def sleep(seconds):
        clock["seconds"] += seconds

    def launch(root, gpu, number, uuid):
        launches.append((gpu, number, clock["seconds"]))
        folder = root / f"group_{number}"
        folder.mkdir()
        night.save(folder / "state.json", {"status": "done", "stage": "done"})
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(night, "datetime", Clock)
    monkeypatch.setattr(night.time, "monotonic", lambda: clock["seconds"])
    monkeypatch.setattr(night.time, "sleep", sleep)
    monkeypatch.setattr(night.signal, "signal", lambda *args: None)
    monkeypatch.setattr(night.subprocess, "check_output",
                        lambda cmd, **kw: f"GPU-{cmd[cmd.index('-i') + 1]}\n")
    monkeypatch.setattr(night, "launch_worker", launch)
    night.supervise(tmp_path, start + timedelta(hours=2))
    assert [(gpu, number) for gpu, number, _ in launches] == list(night.PLAN)
    assert all(seconds >= 7200 for _, _, seconds in launches)


def test_csv_rollback_retains_metrics_backup(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("epoch,time\n1,10\n2,20\n3,30\n")
    trim_csv(path, 2)
    assert [r["epoch"] for r in csv.DictReader(path.open())] == ["1", "2"]
    assert (tmp_path / "results.before_resume_2.csv").read_text().endswith("3,30\n")


def test_optimizer_and_ema_resume_are_restored():
    import torch

    from tools.ratio2_lab.night_resume import resume_trainer_class

    model = torch.nn.Linear(2, 1)
    source = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    source.step()
    checkpoint = {
        "epoch": 4, "best_fitness": 0.5, "optimizer": deepcopy(source.state_dict()),
        "ema": deepcopy(model), "updates": 17,
    }
    trainer_class = resume_trainer_class()
    trainer = object.__new__(trainer_class)
    trainer.resume = True
    trainer.optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    trainer.ema = SimpleNamespace(ema=deepcopy(model), updates=0)
    trainer.epochs = 100
    trainer.args = SimpleNamespace(close_mosaic=10, model='test_last.pt')
    trainer.model = model
    trainer.resume_training(checkpoint)
    assert trainer.start_epoch == 5 and trainer.epochs == 100
    assert trainer.ema.updates == 17 and trainer.best_fitness == 0.5
    assert len(trainer.optimizer.state) == len(source.state)
    for a, b in zip(trainer.optimizer.state.values(), source.state.values(), strict=True):
        torch.testing.assert_close(a["exp_avg"], b["exp_avg"])
    checkpoint["optimizer"]["param_groups"][0]["params"].append(999)
    with pytest.raises(ValueError, match="parameter groups"):
        trainer.resume_training(checkpoint)

def test_worker_module_and_root_are_isolated(tmp_path, monkeypatch):
    calls = []
    def launch(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(pid=123)
    monkeypatch.setattr(night.subprocess, "Popen", launch)
    night.launch_worker(tmp_path, 0, 37, "GPU-zero")
    command, kwargs = calls[0]
    assert command[command.index("-m")+1] == "tools.ratio2_lab.night7_queue"
    assert command[command.index("--worker")+1] == "37"
    assert command[command.index("--root")+1] == str(tmp_path)
    assert kwargs["start_new_session"] is True
    assert night.PLAN.count((0, 37)) == 1
    from tools.ratio2_lab import night_queue as original
    assert original.PLAN == ((0, 49), (0, 53), (1, 46), (1, 50), (2, 47), (2, 51), (3, 48), (3, 52))


def test_check_only_does_not_create_batch_or_start_jobs(tmp_path, monkeypatch):
    absent = tmp_path / "not_created"
    monkeypatch.setattr(night.sys, "argv", ["night7_queue", "--root", str(absent), "--check"])
    monkeypatch.setattr(night, "supervise", lambda *args: pytest.fail("unexpected scheduler"))
    night.main()
    assert not absent.exists()
