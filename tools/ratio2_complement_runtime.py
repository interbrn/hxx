"""Protocol A settings and pre-import GPU selection for the B-based experiments."""

import os
import re
import subprocess


EVAL_CONF = 0.001
EVAL_IOU = 0.7
MAX_DET = 300


def configure_cuda_visibility(gpu_uuid, allow_shared_gpu, *, cpu):
    """Set the physical mask before importing any code that can initialize CUDA."""
    if cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    if gpu_uuid is None:
        return  # An explicit --device can use the shell's preconfigured mask.
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu_uuid):
        raise ValueError("Use --gpu-uuid with the full physical GPU UUID.")
    try:
        available = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
        uuids = {line.strip().casefold(): line.strip() for line in available.splitlines() if line.strip()}
        selected = uuids.get(gpu_uuid.casefold())
        if selected is None:
            raise ValueError(f"No GPU with UUID {gpu_uuid} is visible to nvidia-smi.")
        if not allow_shared_gpu:
            processes = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True,
            )
            if selected.casefold() in {line.strip().casefold() for line in processes.splitlines()}:
                raise ValueError("The selected GPU is busy. Choose an idle GPU or pass --allow-shared-gpu.")
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Cannot verify the physical GPU with nvidia-smi: {error}") from error
    os.environ["CUDA_VISIBLE_DEVICES"] = selected


def check_cuda_visibility(gpu_uuid, device_count):
    """Check CUDA's view after import, before building a detector on cuda:0."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible.casefold() != gpu_uuid.casefold() or device_count != 1:
        raise RuntimeError(f"Expected exactly one CUDA device with UUID {gpu_uuid}; visible mask is {visible!r}.")
