"""Autocast + OOM-backing-off chunked batching, shared by :mod:`.amt` and :mod:`.bit`.

Neither helper imports torch at module scope, so the package stays importable without a GPU stack.
"""

from __future__ import annotations

from typing import Callable

PRECISIONS = ("fp16", "bf16", "fp32")
_AUTOCAST_DTYPES = {"fp16": "float16", "bf16": "bfloat16"}


def autocast_ctx(precision: str, device: object, *, strategy: str):
    """Inference autocast context for ``precision`` (a no-op for ``fp32`` or on CPU)."""
    import contextlib  # noqa: PLC0415

    import torch  # noqa: PLC0415

    name = str(precision).lower()
    if name not in PRECISIONS:
        raise ValueError(f"{strategy} precision must be {' | '.join(PRECISIONS)}, got {precision!r}")
    dtype = _AUTOCAST_DTYPES.get(name)
    if dtype is None or getattr(device, "type", None) != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=getattr(torch, dtype))


def chunked(forward: Callable[[int, int], object], n: int, batch_size: int) -> list:
    """Run ``forward(start, stop)`` over ``[0, n)`` in chunks, returning the outputs in order.

    ``batch_size <= 0`` means one chunk. CUDA OOM halves the chunk and retries, so it is an upper bound.
    """
    import torch  # noqa: PLC0415

    bs = n if batch_size <= 0 else min(batch_size, n)
    out: list = []
    start = 0
    while start < n:
        stop = min(start + bs, n)
        try:
            out.append(forward(start, stop))
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            torch.cuda.empty_cache()
            continue
        start = stop
    return out
