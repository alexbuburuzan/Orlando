"""A plain LoRA checkpoint loaded into a DoRA adapter keeps its function once the magnitudes are re-initialised."""

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn

from ltx_trainer.trainer import LtxvTrainer


def _model(use_dora: bool) -> nn.Module:
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 8, bias=False))
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["0", "1"], init_lora_weights=True, use_dora=use_dora)
    return get_peft_model(base, cfg)


def test_lora_checkpoint_keeps_its_function_in_a_dora_adapter() -> None:
    lora = _model(use_dora=False)
    with torch.no_grad():  # a trained adapter: B is not zero
        for mod in lora.modules():
            if hasattr(mod, "lora_B"):
                mod.lora_B["default"].weight.normal_()
    x = torch.randn(5, 16)
    expected = lora(x)
    state = dict(get_peft_model_state_dict(lora))

    torch.manual_seed(0)
    dora = _model(use_dora=True)
    dora.base_model.model[0].base_layer.weight.data.copy_(lora.base_model.model[0].base_layer.weight)
    dora.base_model.model[1].base_layer.weight.data.copy_(lora.base_model.model[1].base_layer.weight)
    set_peft_model_state_dict(dora, state)
    assert not torch.allclose(dora(x), expected)  # magnitudes still ||W||: the adapter is rescaled

    LtxvTrainer._reinit_dora_magnitudes(dora)
    assert torch.allclose(dora(x), expected, atol=1e-5)
