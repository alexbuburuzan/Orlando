"""Fused DoRA forward vs peft's, DoRA on quanto bases, the DoRA fuse, and the Muon+AdamW facade."""

import copy
from collections import OrderedDict
from collections.abc import Iterator

import pytest
import torch
from optimum.quanto import freeze, qint8, quantize
from peft import LoraConfig, get_peft_model
from torch import nn

from ltx_core.loader.fuse_loras import apply_dora_magnitude, fuse_lora_weights
from ltx_core.loader.primitives import LoraStateDictWithStrength, StateDict
from ltx_trainer import dora_fast
from ltx_trainer.muon_adamw import MuonAdamW


@pytest.fixture(autouse=True)
def _eager_tail(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(dora_fast, "_COMPILE", False)
    monkeypatch.setattr(dora_fast, "_TAIL", None)
    yield
    dora_fast.unpatch_peft_dora_fast()


def _dora_model(base: nn.Module, rank: int = 4, alpha: int | None = None) -> nn.Module:
    model = nn.Sequential(OrderedDict(lin=base))
    cfg = LoraConfig(r=rank, lora_alpha=alpha or rank, target_modules=["lin"], use_dora=True)
    peft_model = get_peft_model(model, cfg)
    layer = peft_model.base_model.model.lin
    torch.manual_seed(0)
    layer.lora_B["default"].weight.data.normal_()
    layer.lora_magnitude_vector["default"].weight.data.mul_(1.3)
    return peft_model


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _run(peft_model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    layer = peft_model.base_model.model.lin
    for name in ("lora_A", "lora_B", "lora_magnitude_vector"):
        getattr(layer, name)["default"].weight.grad = None
    x = x.detach().clone().requires_grad_(True)
    out = peft_model(x)
    (out.float() ** 2).sum().backward()
    grads = [x.grad] + [getattr(layer, n)["default"].weight.grad for n in ("lora_A", "lora_B", "lora_magnitude_vector")]
    return out, grads


@pytest.mark.parametrize("alpha", [4, 8])
@pytest.mark.parametrize("bias", [True, False])
def test_fast_forward_matches_peft(bias: bool, alpha: int) -> None:
    torch.manual_seed(1)
    peft_model = _dora_model(nn.Linear(16, 8, bias=bias), alpha=alpha)
    x = torch.randn(3, 5, 16)
    ref_out, ref_grads = _run(peft_model, x)
    dora_fast.patch_peft_dora_fast()
    dora_fast.patch_peft_dora_fast()  # idempotent
    out, grads = _run(peft_model, x)
    assert torch.allclose(out, ref_out, atol=1e-5, rtol=1e-5)
    for g, r in zip(grads, ref_grads, strict=True):
        assert torch.allclose(g, r, atol=1e-4, rtol=1e-4)


def test_fast_forward_on_quanto_base_trains() -> None:
    torch.manual_seed(2)
    base = nn.Linear(16, 8, bias=False)
    reference = base.weight.detach().clone()
    holder = nn.Sequential(OrderedDict(lin=base))
    quantize(holder, weights=qint8)
    freeze(holder)
    dora_fast.patch_peft_dora_fast()
    peft_model = _dora_model(holder.lin)
    layer = peft_model.base_model.model.lin
    out, grads = _run(peft_model, torch.randn(3, 16))
    assert out.shape == (3, 8)
    assert torch.isfinite(out).all()
    for g in grads:
        assert g is not None
        assert torch.isfinite(g).all()
    init_norm = torch.linalg.norm(reference, dim=1)
    assert torch.allclose(layer.lora_magnitude_vector["default"].weight.detach() / 1.3, init_norm, atol=0.05)


def test_dora_fuse_matches_peft_merge() -> None:
    torch.manual_seed(1)
    peft_model = _dora_model(nn.Linear(8, 6, bias=False), rank=2)
    layer = peft_model.base_model.model.lin
    base = layer.base_layer.weight.detach().clone()
    a, b = layer.lora_A["default"].weight.detach(), layer.lora_B["default"].weight.detach()
    magnitude = layer.lora_magnitude_vector["default"].weight.detach()
    merged = copy.deepcopy(peft_model).merge_and_unload().lin.weight.detach()

    assert torch.allclose(apply_dora_magnitude(base + b @ a, magnitude), merged, atol=1e-5)

    model_sd = StateDict({"lin.weight": base}, torch.device("cpu"), 0, {torch.float32})
    lora_sd = StateDict(
        {"lin.lora_A.weight": a, "lin.lora_B.weight": b, "lin.lora_magnitude_vector.weight": magnitude},
        torch.device("cpu"),
        0,
        {torch.float32},
    )
    rule = fuse_lora_weights.__globals__["bf16_fuse_rule"]
    fused = dict(fuse_lora_weights(model_sd, [LoraStateDictWithStrength(lora_sd, 1.0)], fuse_rule=rule))
    assert torch.allclose(fused["lin.weight"].float(), merged, atol=2e-2)

    with pytest.raises(ValueError, match=r"strength 1\.0"):
        dict(fuse_lora_weights(model_sd, [LoraStateDictWithStrength(lora_sd, 0.5)], fuse_rule=rule))


def test_muon_adamw_steps_both_groups_and_roundtrips_state() -> None:
    torch.manual_seed(3)
    mat = nn.Parameter(torch.randn(6, 4))
    vec = nn.Parameter(torch.randn(6))
    opt = MuonAdamW([mat, vec], lr=1e-2, muon_kwargs={"weight_decay": 0.0}, adamw_kwargs={"weight_decay": 0.0})
    sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.5, total_iters=2)
    before = (mat.detach().clone(), vec.detach().clone())
    for _ in range(2):
        mat.grad, vec.grad = torch.randn_like(mat), torch.randn_like(vec)
        opt.step()
        opt.zero_grad()
        sched.step()
    assert not torch.equal(mat, before[0])
    assert not torch.equal(vec, before[1])
    assert all(g["lr"] == pytest.approx(5e-3) for g in opt.param_groups)
    assert all(g["lr"] == pytest.approx(5e-3) for g in opt.muon.param_groups + opt.adamw.param_groups)
    assert "momentum_buffer" in opt.state[mat]
    assert "exp_avg" in opt.state[vec]

    sd = copy.deepcopy(opt.state_dict())
    opt2 = MuonAdamW([mat, vec], lr=1e-2, muon_kwargs={"weight_decay": 0.0}, adamw_kwargs={"weight_decay": 0.0})
    opt2.load_state_dict(sd)
    assert opt2.muon.state is opt2.state
    assert opt2.adamw.param_groups[0] is opt2.param_groups[1]
    assert torch.equal(opt2.state[mat]["momentum_buffer"], opt.state[mat]["momentum_buffer"])
    assert opt2.param_groups[0]["lr"] == pytest.approx(5e-3)
    mat.grad, vec.grad = torch.randn_like(mat), torch.randn_like(vec)
    opt2.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled tail needs a GPU")
def test_compiled_tail_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dora_fast, "_COMPILE", True)
    monkeypatch.setattr(dora_fast, "_TAIL", None)
    torch.manual_seed(4)
    peft_model = _dora_model(nn.Linear(32, 16, bias=True)).to("cuda", torch.bfloat16)
    x = torch.randn(2, 7, 32, device="cuda", dtype=torch.bfloat16)
    ref_out, ref_grads = _run(peft_model, x)
    dora_fast.patch_peft_dora_fast()
    out, grads = _run(peft_model, x)
    # bf16: peft and the fused tail round differently, so compare relative L2 error rather than elementwise.
    assert _rel(out, ref_out) < 1e-2
    for g, r in zip(grads, ref_grads, strict=True):
        assert _rel(g, r) < 2e-2
