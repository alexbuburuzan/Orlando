# Modified for Orlando from LTX-2.x (Lightricks, https://github.com/Lightricks/LTX-2); see LICENSE.md, Section 3.
"""GPU memory management utilities for training and inference."""

import functools
import gc
import json
import subprocess
from typing import Callable, TypeVar

import torch

from ltx_trainer import logger

F = TypeVar("F", bound=Callable)


def free_gpu_memory(log: bool = False) -> None:
    """Free GPU memory by running garbage collection and emptying CUDA cache.
    Args:
        log: If True, log memory stats after clearing
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if log:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            logger.debug(f"GPU memory freed. Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


class free_gpu_memory_context:  # noqa: N801
    """Context manager and decorator to free GPU memory before and/or after execution.
    Can be used as a decorator:
        @free_gpu_memory_context(after=True)
        def my_function():
            ...
    Or as a context manager:
        with free_gpu_memory_context():
            heavy_operation()
    Args:
        before: Free memory before execution (default: False)
        after: Free memory after execution (default: True)
        log: Log memory stats when freeing (default: False)
    """

    def __init__(self, *, before: bool = False, after: bool = True, log: bool = False) -> None:
        self.before = before
        self.after = after
        self.log = log

    def __enter__(self) -> "free_gpu_memory_context":
        if self.before:
            free_gpu_memory(log=self.log)
        return self

    def __exit__(self, exc_type: type | None, exc_val: Exception | None, exc_tb: object) -> None:
        if self.after:
            free_gpu_memory(log=self.log)

    def __call__(self, func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> object:
            with self:
                return func(*args, **kwargs)

        return wrapper  # type: ignore


_QUERY_ERRORS = (subprocess.CalledProcessError, FileNotFoundError, json.JSONDecodeError, KeyError, ValueError)


def _nvidia_smi_memory_mb(device_id: int) -> float:
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader", "-i", str(device_id)],
        encoding="utf-8",
    )
    return float(result.strip())


def _gpustat_memory_mb(device_id: int) -> float:
    """gpustat's `memory.used`, for hosts without nvidia-smi on PATH (the Athena cluster)."""
    gpus = json.loads(subprocess.check_output(["gpustat", "--json"], encoding="utf-8"))["gpus"]
    gpu = next((g for g in gpus if g["index"] == device_id), None)
    if gpu is None:
        raise KeyError(f"GPU index {device_id} not found in gpustat output")
    return float(gpu["memory.used"])


def get_gpu_memory_gb(device: torch.device) -> float:
    """Get current GPU memory usage in GB, whole-device (not just this process's allocations).

    Tries nvidia-smi, then gpustat (clusters ship one or the other), then torch's own accounting.
    """
    device_id = device.index if device.index is not None else 0
    for query in (_nvidia_smi_memory_mb, _gpustat_memory_mb):
        try:
            return query(device_id) / 1024  # MB -> GB
        except _QUERY_ERRORS as e:
            logger.debug(f"GPU memory query {query.__name__} failed: {e}")
    logger.warning("No nvidia-smi or gpustat available; reporting torch-allocated memory only")
    return torch.cuda.memory_allocated(device) / 1024**3
