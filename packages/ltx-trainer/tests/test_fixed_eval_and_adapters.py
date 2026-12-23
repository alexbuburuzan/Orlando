"""Fixed eval draws and clip-list filtering."""

import json
from pathlib import Path

import torch
from torch.utils.data import default_collate

from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.timestep_samplers import UniformTimestepSampler
from ltx_trainer.training_strategies.keyframe_conditioning import (
    FixedDraw,
    KeyframeConditioningConfig,
    KeyframeConditioningStrategy,
)

CHANNELS, FRAMES, HEIGHT, WIDTH, CANDIDATES, PROMPT_LEN, PROMPT_DIM = 4, 3, 2, 2, 2, 5, 8
TOKENS_PER_FRAME = HEIGHT * WIDTH
VIDEO_SEQ_LEN = FRAMES * TOKENS_PER_FRAME


def _latents(seed: int, gloss: str) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "latents": torch.randn(CHANNELS, FRAMES, HEIGHT, WIDTH, generator=g),
        "num_frames": FRAMES,
        "height": HEIGHT,
        "width": WIDTH,
        "fps": 25.0,
        "cond_frame_idxs": [3, 7],
        "cond_latents": torch.randn(CANDIDATES, CHANNELS, 1, HEIGHT, WIDTH, generator=g),
        "dataset": "bobsl",
        "glosses": json.dumps([gloss]),
        "gloss_latent_mask": torch.tensor([0.0, 1.0, 0.0]),
    }


def _conditions(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "video_prompt_embeds": torch.randn(PROMPT_LEN, PROMPT_DIM, generator=g),
        "audio_prompt_embeds": torch.randn(PROMPT_LEN, PROMPT_DIM, generator=g),
        "prompt_attention_mask": torch.ones(PROMPT_LEN, dtype=torch.bool),
        "prompt": f"clip {seed}",
    }


def _batch() -> dict:
    return default_collate(
        [{"latents": _latents(i, g), "conditions": _conditions(i), "idx": i} for i, g in enumerate(("cat", "dog"))]
    )


def _write_layout(root: Path, names: list[str]) -> None:
    for i, name in enumerate(names):
        for src, payload in (("latents", _latents(i, "cat")), ("conditions", _conditions(i))):
            path = root / src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)


def test_clip_list_filters_samples(tmp_path: Path) -> None:
    _write_layout(tmp_path, ["vid/a.pt", "vid/b.pt", "other/c.pt"])
    full = PrecomputedDataset(str(tmp_path), ["latents", "conditions"])
    assert len(full) == 3

    listed = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], clip_list=["vid/b.pt", "other/c.pt"])
    assert sorted(listed.rel_path(i) for i in range(len(listed))) == ["other/c.pt", "vid/b.pt"]

    list_file = tmp_path / "clips.txt"
    list_file.write_text("# comment\nvid/a.pt\theldout\nmissing/x.pt\n")
    from_file = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], clip_list=list_file)
    assert len(from_file) == 1
    assert from_file.rel_path(0) == "vid/a.pt"
    assert from_file[0]["latents"]["glosses"] == json.dumps(["cat"])


def test_fixed_draw_is_deterministic_and_splits_losses() -> None:
    config = KeyframeConditioningConfig(cond_dropout_p=0.5, outside_gloss_cond_p=0.5, cross_clip_cond_p=0.5)
    strategy = KeyframeConditioningStrategy(config)
    sampler = UniformTimestepSampler()
    fixed = FixedDraw(
        sigma=torch.tensor([0.3, 0.8]),
        noise=torch.randn(2, CHANNELS, FRAMES, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(7)),
        cond_idx=1,
    )

    first = strategy.prepare_training_inputs(_batch(), sampler, fixed=fixed)
    second = strategy.prepare_training_inputs(_batch(), sampler, fixed=fixed)
    assert torch.equal(first.video.latent, second.video.latent)
    assert torch.equal(first.video.timesteps, second.video.timesteps)
    assert torch.equal(first.video.positions, second.video.positions)

    # Frame 0 held clean, the candidate block always appended (no dropout draws under `fixed`).
    seq = first.video.latent.shape[1]
    assert seq == VIDEO_SEQ_LEN + TOKENS_PER_FRAME
    assert torch.all(first.video.timesteps[:, :TOKENS_PER_FRAME] == 0)
    assert torch.all(first.video.timesteps[0, TOKENS_PER_FRAME:VIDEO_SEQ_LEN] == 0.3)
    assert torch.all(first.video.timesteps[:, VIDEO_SEQ_LEN:] == 0)
    # Candidate 1 sits at pixel frame 7 -> 7/25 s.
    assert torch.allclose(first.video.positions[0, 0, VIDEO_SEQ_LEN:, 0], torch.full((TOKENS_PER_FRAME,), 7 / 25))

    assert first.video_gloss_mask.shape == (2, seq)
    assert first.video_gloss_mask.sum(dim=1).tolist() == [TOKENS_PER_FRAME, TOKENS_PER_FRAME]
    pred = first.video_targets.clone()
    pred[first.video_gloss_mask] += 1.0
    losses = strategy.region_losses(pred, first)
    assert torch.allclose(losses["gloss"], torch.ones(2))
    assert torch.allclose(losses["nongloss"], torch.zeros(2))
    assert torch.all(losses["all"] > 0)

    random_a = strategy.prepare_training_inputs(_batch(), sampler)
    random_b = strategy.prepare_training_inputs(_batch(), sampler)
    assert not torch.equal(
        random_a.video.latent[:, TOKENS_PER_FRAME:VIDEO_SEQ_LEN],
        random_b.video.latent[:, TOKENS_PER_FRAME:VIDEO_SEQ_LEN],
    )
