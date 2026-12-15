"""Deduplication tests use fake processes and never stop live training."""
from pathlib import Path
import signal

import pytest

from tools.ratio2_lab import dedup_original_queue as d
from tools.ratio2_lab.night_queue import read, save


def node(pid, root, gpu=None, parent=1, group=None, start="42"):
    args = ["bash", str(root/"run.sh"), str(root)] if group is None else ["python", "-m", "tools.ratio2_lab", "--group", str(group)]
    return {"pid":pid,"ppid":parent,"pgid":99,"start":start,"args":args,
            "fd1":str(root/f"train_gpu{gpu}.log") if gpu is not None else "/dev/null"}


def test_prune_only_duplicate_queue_numbers():
    text = ('run_queue train_gpu0 0 train 1 13 33 37 45 49 53 >"$root/train_gpu0.log" &\n'
            'run_queue train_gpu2 2 train 15 19 23 27 31 35 47 51 >>"$root/train_gpu2.log" &\n'
            'run_queue reuse_gpu0 0 reuse 39 40 >"$root/reuse_gpu0.log" &\n')
    new = d.prune_script(text)
    assert 'train 1 13 33 >' in new
    assert 'train 15 19 23 27 31 >>' in new
    assert 'reuse 39 40 >' in new
    assert d.prune_script(new) == new


def test_shared_process_group_does_not_stop_card2(tmp_path, monkeypatch):
    table = {}
    for gpu, group in ((0,37),(1,38),(2,31),(3,32)):
        parent = 10+gpu
        table[parent] = node(parent,tmp_path,gpu)
        table[100+gpu] = node(100+gpu,tmp_path,parent=parent,group=group)
    sent = []
    def signal_one(identity, action):
        sent.append((identity["pid"],action))
        if action == signal.SIGTERM:
            table.pop(identity["pid"],None)
        return True
    monkeypatch.setattr(d,"records",lambda:dict(table))
    monkeypatch.setattr(d,"send",signal_one)
    branches=d.layout(tmp_path,table)
    assert d.stop_verified_branches(tmp_path,branches) == 6
    assert set(table) == {12,102}
    assert all(pid not in (12,102) for pid,_ in sent)
    assert all(r["pgid"]==99 for r in table.values())


def test_refuses_unverified_group(tmp_path):
    table={10:node(10,tmp_path,0),100:node(100,tmp_path,parent=10,group=33)}
    with pytest.raises(RuntimeError,match="unverified"):
        d.layout(tmp_path,table)


def test_reused_pid_is_not_signalled(tmp_path,monkeypatch):
    original=node(10,tmp_path,0,start="old")
    current=node(10,tmp_path,0,start="new")
    monkeypatch.setattr(d,"records",lambda:{10:current})
    monkeypatch.setattr(d.os,"kill",lambda *a:pytest.fail("reused PID"))
    assert d.send(original,signal.SIGTERM) is False


def test_gpu2_receipts_skip_completed_only_and_are_idempotent(tmp_path):
    (tmp_path/"train_gpu2.log").write_text("currently training group 31\n")
    receipts={n:{"best":f"/canonical/{n}/best.pt","best_sha256":f"sha{n}",
                 "val_metrics":f"/canonical/{n}/val.json","test_metrics":f"/canonical/{n}/test.json"}
              for n in (35,47,51)}
    d.register_gpu2_skips(tmp_path,receipts)
    first=(tmp_path/"train_gpu2.log").read_text()
    d.register_gpu2_skips(tmp_path,receipts)
    assert (tmp_path/"train_gpu2.log").read_text() == first
    assert "组31全部完成" not in first
    assert " | " not in first  # Existing watch must still find the real stage-log path.
    assert "卡2继续当前组31" in first
    for n in (35,47,51):
        assert first.count(f"组{n}全部完成") == 1
        assert f"/canonical/{n}/best.pt" in first


def test_incomplete_canonical_experiment_is_rejected(tmp_path):
    root=tmp_path/"original"
    root.mkdir()
    with pytest.raises(RuntimeError,match="not completely"):
        d.audit_group(root,37)
