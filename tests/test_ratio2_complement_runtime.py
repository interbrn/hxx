"""Check the CUDA mask at the first torch import without using a physical GPU."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


GPU_UUID = "GPU-11111111-1111-1111-1111-111111111111"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def simulated_gpu(tmp_path):
    (tmp_path / "sitecustomize.py").write_text(
        "import os, subprocess\n"
        "original = subprocess.check_output\n"
        "def query(command, *args, **kwargs):\n"
        "    if command[0] == 'nvidia-smi':\n"
        f"        return {GPU_UUID!r} if command[1] == '--query-gpu=uuid' else os.environ.get('SIMULATED_BUSY', '')\n"
        "    return original(command, *args, **kwargs)\n"
        "subprocess.check_output = query\n",
        encoding="utf-8",
    )
    (tmp_path / "torch.py").write_text(
        "import os\nprint(os.environ['CUDA_VISIBLE_DEVICES'])\nraise SystemExit(0)\n", encoding="utf-8",
    )
    return {**os.environ, "PYTHONPATH": str(tmp_path), "CUDA_VISIBLE_DEVICES": "-1"}


@pytest.mark.parametrize(("module", "args"), [
    ("tools.run_ratio2_complements", ["--group", "B_L_out"]),
    ("tools.ratio2_p4_score", ["--reference-run", "unused", "--output", "unused.pt", "--train"]),
])
def test_physical_uuid_is_set_before_torch_import(simulated_gpu, module, args):
    process = subprocess.run(
        [sys.executable, "-m", module, *args, "--gpu-uuid", GPU_UUID],
        cwd=ROOT, env=simulated_gpu, capture_output=True, text=True, check=True,
    )
    assert process.stdout.strip() == GPU_UUID


def test_occupied_gpu_is_reported_before_torch_import(simulated_gpu):
    command = [sys.executable, "-m", "tools.run_ratio2_complements", "--group", "B_L_out", "--gpu-uuid", GPU_UUID]
    env = {**simulated_gpu, "SIMULATED_BUSY": GPU_UUID}
    busy = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert busy.returncode == 2 and "selected GPU is busy" in busy.stderr
    assert not busy.stdout
    shared = subprocess.run(
        [*command, "--allow-shared-gpu"], cwd=ROOT, env=env, capture_output=True, text=True, check=True,
    )
    assert shared.stdout.strip() == GPU_UUID
