"""DiTSource follows the caller's clip order and keys features by block and sigma."""

import pytest
import torch
from test_readout_features import CONTEXT_DIM, LEAF, L, _extractor

from ltx_trainer.readout.dit_source import DiTSource, feature_name
from ltx_trainer.readout.features import _CaptionEmbeddings

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _real_clips(n: int) -> list[str]:
    files = sorted((LEAF / "latents").glob("*/*.pt"))[:n]
    return [str(f.relative_to(LEAF / "latents")) for f in files]


@pytest.mark.skipif(not (LEAF / "latents").exists(), reason="latent leaf not present")
def test_dit_source_orders_and_names_features() -> None:
    clips = _real_clips(3)
    ex = _extractor((0, 1))
    ex.latent_root = LEAF
    ex.caption = _CaptionEmbeddings(torch.randn(L, CONTEXT_DIM), torch.ones(L, dtype=torch.long), "generic")
    src = DiTSource(None, None, (0, 1), (0.0, 0.5), LEAF, torch.device(DEVICE), extractor=ex, num_workers=0)
    order = [clips[2], clips[0], clips[1]]
    seen = []
    for ids, feats in src.iter_clips(order, batch_size=2):
        seen.extend(ids)
        assert set(feats) == {feature_name(b, s) for b in (0, 1) for s in (0.0, 0.5)}
        f = feats[feature_name(1, 0.5)]
        assert f.shape == (len(ids), 11, 16, 16, 128)
        assert torch.isfinite(f).all()
    assert seen == order
    assert src.layers == ("b00_s0", "b01_s0", "b00_s0.5", "b01_s0.5")
