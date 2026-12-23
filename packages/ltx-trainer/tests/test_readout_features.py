"""Readout feature extraction: token accounting, sigma-0 inputs, hook reshaping, real-leaf collate."""

import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import default_collate

from ltx_core.model.transformer.model_configurator import LTXVideoOnlyModelConfigurator
from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.readout.features import DiTFeatureExtractor, _CaptionEmbeddings
from ltx_trainer.training_strategies.keyframe_conditioning import (
    KeyframeConditioningConfig,
    KeyframeConditioningStrategy,
)

C, F, H, W, K, L = 128, 11, 16, 16, 5, 1024
DIM, CONTEXT_DIM = 128, 128
LEAF = Path(__file__).resolve().parents[3] / "data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _PassThroughProcessor(torch.nn.Module):
    """Stands in for the Gemma connector: the pre-connector features are already the context."""

    audio_connector = None

    def create_embeddings(
        self, video_features: torch.Tensor, _audio_features: None, additive_mask: torch.Tensor
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        return video_features, None, (additive_mask == 0).to(video_features.dtype)


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    cfg = {
        "num_attention_heads": 4,
        "attention_head_dim": DIM // 4,
        "num_layers": 2,
        "cross_attention_dim": CONTEXT_DIM,
        "caption_proj_before_connector": True,
        "in_channels": C,
        "out_channels": C,
        "dropout": 0.0,
        "attention_bias": True,
        "num_vector_embeds": None,
        "activation_fn": "gelu-approximate",
        "num_embeds_ada_norm": 1000,
        "use_linear_projection": False,
        "only_cross_attention": False,
        "cross_attention_norm": True,
        "double_self_attention": False,
        "upcast_attention": False,
        "standardization_norm": "rms_norm",
        "norm_elementwise_affine": False,
        "qk_norm": "rms_norm",
        "positional_embedding_type": "rope",
        "use_middle_indices_grid": True,
    }
    model = LTXVideoOnlyModelConfigurator.from_metadata({"config": {"transformer": cfg}}).float()
    # Checkpoint-less build: parameters are torch.empty, so give them finite values.
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.02)
    return model


def _latents(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "latents": torch.randn(C, F, H, W, generator=g),
        "num_frames": F,
        "height": H,
        "width": W,
        "fps": 25.0,
        "num_real_frames": 81,
        "cond_frame_idxs": [78, 52, 48, 4, 60][:K],
        "cond_latents": torch.randn(K, C, 1, H, W, generator=g),
        "dataset": "bobsl",
        "glosses": json.dumps(["ball"]),
        "gloss_frame_spans": json.dumps([[8, 46]]),
        "gloss_latent_spans": json.dumps([[1, 6]]),
        "gloss_latent_mask": (torch.arange(F) >= 1).float() * (torch.arange(F) <= 6).float(),
    }


def _extractor(layers: tuple[int, ...] = (0, 1)) -> DiTFeatureExtractor:
    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(cross_clip_cond_p=0.0))
    ex = DiTFeatureExtractor.from_modules(_tiny_model(), _PassThroughProcessor(), strategy, layers, DEVICE)
    ex.caption = _CaptionEmbeddings(torch.randn(L, CONTEXT_DIM), torch.ones(L, dtype=torch.long), "generic")
    ex.keep_velocity = True
    return ex


def test_hooks_split_window_and_keyframe_tokens() -> None:
    ex = _extractor()
    batch = default_collate([{"latents": _latents(i), "idx": i} for i in range(2)])
    feats = ex.extract(batch, 0.5, names=["a/x.pt", "a/y.pt"])
    assert sorted(feats.window) == [0, 1]
    assert feats.window[1].shape == (2, F, H, W, DIM)
    assert torch.isfinite(feats.window[1]).all()
    assert feats.keyframe[1].shape == (2, H, W, DIM)
    assert feats.velocity.shape == (2, F, H, W, C)
    assert feats.latent_shape == (F, H, W)
    # The hooked tensor is the block's own output: window first, keyframe block last.
    block_out = {}

    def grab(_m: torch.nn.Module, _a: object, _k: object, out: tuple) -> None:
        block_out["x"] = out[0].x.clone()

    handle = ex.model.transformer_blocks[1].register_forward_hook(grab, with_kwargs=True)
    again = ex.extract(batch, 0.5, names=["a/x.pt", "a/y.pt"])
    handle.remove()
    x = block_out["x"]
    assert x.shape[1] == F * H * W + H * W
    assert torch.equal(again.window[1].reshape(2, -1, DIM), x[:, : F * H * W])
    assert torch.equal(again.keyframe[1].reshape(2, -1, DIM), x[:, F * H * W :])
    assert torch.equal(again.window[1], feats.window[1])  # fixed noise: deterministic
    ex.close()


def test_sigma_zero_is_clean_and_timestep_free() -> None:
    ex = _extractor(layers=(1,))
    batch = default_collate([{"latents": _latents(0), "idx": 0}])
    feats = ex.extract(batch, 0.0, names=["a/x.pt"])
    video = ex.last_inputs.video
    assert torch.all(video.timesteps == 0)
    assert torch.all(video.sigma == 0)
    clean = ex.strategy._video_patchifier.patchify(batch["latents"]["latents"].to(video.latent.device))
    assert torch.equal(video.latent[:, : F * H * W], clean.to(video.latent.dtype))
    assert feats.window[1].shape == (1, F, H, W, DIM)
    with pytest.raises(ValueError, match="out of range"):
        DiTFeatureExtractor.from_modules(_tiny_model(), _PassThroughProcessor(), ex.strategy, (5,), DEVICE)
    ex.close()


@pytest.mark.skipif(not (LEAF / "latents").is_dir(), reason="real leaf not on this machine")
def test_real_leaf_collates_through_the_extractor() -> None:
    files = sorted((LEAF / "latents").glob("*/*.pt"))[:2]
    if not files:
        pytest.skip("no latent files yet")
    rel = [str(f.relative_to(LEAF / "latents")) for f in files]
    ex = _extractor(layers=(1,))
    ex.latent_root = LEAF
    dataset = ex.dataset(rel)
    assert isinstance(dataset, PrecomputedDataset)
    assert len(dataset) == len(rel)
    sample = dataset[0]["latents"]
    assert sample["latents"].shape[0] == C
    feats = list(ex.iter_clips(rel, sigmas=[0.0, 0.25], batch_size=len(rel), num_workers=0))
    assert [f.sigma for f in feats] == [0.0, 0.25]
    assert feats[0].window[1].shape == (len(rel), *sample["latents"].shape[1:], DIM)
    assert feats[0].names == [dataset.rel_path(i) for i in range(len(rel))]
    ex.close()


def test_cross_attention_taps_and_active_taps() -> None:
    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(cross_clip_cond_p=0.0))
    ex = DiTFeatureExtractor.from_modules(
        _tiny_model(), _PassThroughProcessor(), strategy, (1,), DEVICE, keyframe=False
    )
    ex.taps, ex.active_taps = ("out", "xq", "xo", "xk"), {"out", "xq", "xo", "xk"}
    ex.close()
    ex._register_hooks()
    offsets = [(0, 0), (0, 3), (3, 9), (9, 14)]
    ex.caption = _CaptionEmbeddings(torch.randn(L, CONTEXT_DIM), torch.ones(L, dtype=torch.long), "the house", offsets)
    assert ex.caption.word_positions(4, 9) == [2]  # "house" sits in the second real token
    batch = default_collate([{"latents": _latents(0), "idx": 0}])
    feats = ex.extract(batch, 0.5, names=["a/x.pt"])
    assert feats.window[1].shape == feats.window["1xq"].shape == feats.window["1xo"].shape == (1, F, H, W, DIM)
    assert feats.context["1xk"].shape == (1, L, DIM)
    assert "1xk" not in feats.window
    # the xq / xk taps are the cross-attention's own normed queries and keys
    seen = {}
    attn2 = ex.model.transformer_blocks[1].attn2
    handles = [
        attn2.q_norm.register_forward_hook(lambda _m, _a, out: seen.__setitem__("q", out.clone())),
        attn2.k_norm.register_forward_hook(lambda _m, _a, out: seen.__setitem__("k", out.clone())),
    ]
    again = ex.extract(batch, 0.5, names=["a/x.pt"])
    for h in handles:
        h.remove()
    assert torch.equal(again.window["1xq"].reshape(1, -1, DIM), seen["q"])
    assert torch.equal(again.context["1xk"], seen["k"])
    ex.active_taps = {"xk"}
    only_keys = ex.extract(batch, 0.5, names=["a/x.pt"])
    assert only_keys.window == {}
    assert list(only_keys.context) == ["1xk"]
    assert torch.equal(only_keys.context["1xk"], feats.context["1xk"])
    ex.close()


def test_multi_block_probe_shapes_and_mix_weights() -> None:
    from ltx_trainer.readout.probes import MultiBlockAttentiveProbe  # noqa: PLC0415

    x = torch.randn(3, 5, 8, 4, 4, 32)
    for mode in ("attend", "mix", "mix_norm", "mix_shared"):
        probe = MultiBlockAttentiveProbe(32, 7, num_blocks=5, mode=mode, width=16, heads=2)
        assert probe(x).shape == (3, 7)
    assert torch.allclose(probe.block_weights().sum(), torch.tensor(1.0))
    assert probe.proj.shape[0] == 1  # mix_shared: one projection for every block


def test_no_keyframe_appends_nothing_and_leaves_frame0_noisy() -> None:
    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(cross_clip_cond_p=0.0))
    ex = DiTFeatureExtractor.from_modules(
        _tiny_model(), _PassThroughProcessor(), strategy, (1,), DEVICE, keyframe=False
    )
    ex.caption = _CaptionEmbeddings(torch.randn(L, CONTEXT_DIM), torch.ones(L, dtype=torch.long), "generic")
    batch = default_collate([{"latents": _latents(0), "idx": 0}])
    feats = ex.extract(batch, 0.5, names=["a/x.pt"])
    video = ex.last_inputs.video
    assert video.latent.shape[1] == F * H * W  # no appended keyframe block
    assert torch.all(video.timesteps == 0.5)  # frame 0 not held clean
    assert feats.window[1].shape == (1, F, H, W, DIM)
    assert feats.keyframe == {}
    ex.close()
