"""peft DoRA with a cheap column norm and one fused output scale.

peft's own forward makes five elementwise passes over the [tokens, out] activations per layer; on the 22B DiT
that costs 1.4x LoRA step time. Same math as NVlabs' dora_simple forward.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from types import ModuleType

import torch
from torch import nn

_COMPILE = os.environ.get("LTX_DORA_COMPILE", "1") != "0"
_TAIL = None
_PEFT_FORWARD = None


def _tail(
    result: torch.Tensor, lora: torch.Tensor, s: torch.Tensor, scaling: float, bias: torch.Tensor | None
) -> torch.Tensor:
    out = s * (result + scaling * lora)
    return out if bias is None else out + (1 - s) * bias


def _tail_fn() -> Callable[..., torch.Tensor]:
    global _TAIL  # noqa: PLW0603
    if _TAIL is None:
        _TAIL = torch.compile(_tail) if _COMPILE else _tail
    return _TAIL


def column_norm(
    dora: nn.Module, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    """||W + scaling * B A|| per output row from cached ||W||^2 and two [out, r] products, no [out, in] temporaries."""
    with torch.no_grad():
        w_sq = getattr(dora, "_ltx_w_sq", None)
        if w_sq is None or w_sq.device != weight.device:
            w_sq = weight.float().square().sum(1)
            dora._ltx_w_sq = w_sq
        wa = (weight @ lora_a.t().to(weight.dtype)).float()
        b = lora_b.float()
        aat = lora_a.float() @ lora_a.float().t()
        n2 = w_sq + 2 * scaling * (wa * b).sum(1) + scaling**2 * ((b @ aat) * b).sum(1)
        return n2.clamp_min(1e-12).sqrt()


def _fast_forward(
    module: nn.Module, active_adapter: str, x: torch.Tensor, result: torch.Tensor, **kwargs: object
) -> torch.Tensor:
    from peft.tuners.lora import dora as peft_dora  # noqa: PLC0415

    dropout = module.lora_dropout[active_adapter]
    if module.training and not isinstance(dropout, nn.Identity):
        # Dropout on the LoRA input breaks the shared base result; peft's path recomputes it.
        return _PEFT_FORWARD(module, active_adapter, x, result, **kwargs)
    lora_a = module.lora_A[active_adapter]
    lora_b = module.lora_B[active_adapter]
    scaling = module.scaling[active_adapter]
    dora = module.lora_magnitude_vector[active_adapter]
    base = module.get_base_layer()
    with torch.no_grad():
        weight = peft_dora.dequantize_module_weight(base)
        norm = column_norm(dora, weight, lora_a.weight, lora_b.weight, scaling)
    s = (dora.weight.float() / norm).to(result.dtype).view(*([1] * (result.ndim - 1)), -1)
    lora = lora_b(lora_a(x)).to(result.dtype)
    bias = None if base.bias is None else base.bias.to(result.dtype)
    return _tail_fn()(result, lora, s, scaling, bias)


_fast_forward._ltx_fast = True  # type: ignore[attr-defined]


def _patch_quanto_dequantize(peft_dora: ModuleType) -> None:
    """peft only dequantizes bnb/HQQ/torchao bases; route quanto QTensors through QTensor.dequantize()."""
    from optimum.quanto import QTensor  # noqa: PLC0415

    original = peft_dora.dequantize_module_weight
    if getattr(original, "_quanto_patched", False):
        return

    def dequantize(module: nn.Module) -> torch.Tensor:
        weight = getattr(module, "weight", None)
        return weight.dequantize() if isinstance(weight, QTensor) else original(module)

    dequantize._quanto_patched = True  # type: ignore[attr-defined]
    peft_dora.dequantize_module_weight = dequantize


def patch_peft_dora_fast() -> None:
    """Replace peft's DoraLinearVariant.forward with the fused one. Idempotent."""
    global _PEFT_FORWARD  # noqa: PLW0603
    from peft.tuners.lora import dora as peft_dora  # noqa: PLC0415
    from peft.tuners.lora import variants  # noqa: PLC0415

    _patch_quanto_dequantize(peft_dora)
    if getattr(variants.DoraLinearVariant.forward, "_ltx_fast", False):
        return
    _PEFT_FORWARD = variants.DoraLinearVariant.forward
    variants.DoraLinearVariant.forward = staticmethod(_fast_forward)


def unpatch_peft_dora_fast() -> None:
    from peft.tuners.lora import variants  # noqa: PLC0415

    if _PEFT_FORWARD is not None:
        variants.DoraLinearVariant.forward = staticmethod(_PEFT_FORWARD)
