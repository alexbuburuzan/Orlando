"""Muon on the trainable matrices plus AdamW on the non-2D params (DoRA magnitudes), behind one Optimizer."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch.optim import AdamW, Muon, Optimizer


class MuonAdamW(Optimizer):
    def __init__(self, params: Iterable[torch.Tensor], lr: float, muon_kwargs: dict, adamw_kwargs: dict) -> None:
        params = list(params)
        matrices = [p for p in params if p.ndim == 2]
        rest = [p for p in params if p.ndim != 2]
        if not matrices or not rest:
            raise ValueError("MuonAdamW needs both 2D and non-2D trainable parameters")
        self.muon = Muon(matrices, lr=lr, **muon_kwargs)
        self.adamw = AdamW(rest, lr=lr, **adamw_kwargs)
        super().__init__(params, {"lr": lr})
        self._bind()

    def _bind(self) -> None:
        # Inner optimizers step over the facade's group dicts and state: schedulers and offload see one optimizer.
        n = len(self.muon.param_groups)
        if len(self.param_groups) == n + len(self.adamw.param_groups):
            self.muon.param_groups = self.param_groups[:n]
            self.adamw.param_groups = self.param_groups[n:]
        else:
            self.param_groups = self.muon.param_groups + self.adamw.param_groups
        self.muon.state = self.state
        self.adamw.state = self.state

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> None:
        if closure is not None:
            raise ValueError("MuonAdamW does not support closures")
        self.muon.step()
        self.adamw.step()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._bind()
