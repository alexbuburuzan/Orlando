"""Background-token drop: the footprint script, footprint -> kept tokens, dataset, strategy, and the sampler's plan."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch.utils.data import default_collate

from ltx_trainer.bg_tokens import (
    BgDropConfig,
    PriorRule,
    SamplingDropConfig,
    TokenBlocks,
    TokenDropDenoiser,
    full_frame_step,
    keyframe_is_cutout,
    keyframe_keep,
    prior_tokens,
    reach_prior,
    sampling_config,
    segment_keep,
)
from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.timestep_samplers import UniformTimestepSampler
from ltx_trainer.training_strategies.keyframe_conditioning import (
    KeyframeConditioningConfig,
    KeyframeConditioningStrategy,
)

_spec = importlib.util.spec_from_file_location(
    "bg_token_masks", Path(__file__).resolve().parents[1] / "scripts" / "bg_token_masks.py"
)
bg_token_masks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bg_token_masks)
_reach_spec = importlib.util.spec_from_file_location(
    "signer_reach_common", Path(__file__).resolve().parents[1] / "scripts" / "signer_reach" / "common.py"
)
reach_common = importlib.util.module_from_spec(_reach_spec)
_reach_spec.loader.exec_module(reach_common)

COLOUR = (196, 233, 231)
SIGNER = (20, 20, 30)


def _frames(t: int = 17, size: int = 128) -> np.ndarray:
    """Flat-colour frames on a 4 x 4 token grid with a signer block in tokens (2..3, 1..2)."""
    fr = np.empty((t, size, size, 3), np.uint8)
    fr[:] = COLOUR
    fr[:, 64:128, 32:96] = SIGNER
    return fr


def test_mask_script_removes_detached_glitch_and_keeps_large_blobs() -> None:
    fr = _frames()
    fr[5, 2:6, 2:20] = (150, 180, 180)  # faint thin streak in token (0, 0), far from the signer, one frame
    fr[:, 0:40, 100:128] = (90, 60, 40)  # a second person: large, far, never a glitch
    m = bg_token_masks.clip_masks(fr, COLOUR, num_latent=3, cond_idxs=[0, 16], diff=24, gap=16, area=1000)
    assert m["glitch_blobs"] == 1
    assert not m["mask"][0, 0]
    assert m["mask"][2:4, 1:3].all()
    assert m["mask"][0:2, 3].all()
    assert m["mask"].sum() == 4 + 2  # the signer's 2 x 2 tokens + the person's two cells (rows 0-1, column 3)
    assert m["frames"].shape == (3, 4, 4) and m["cond"].shape == (2, 4, 4)


def test_mask_script_maps_pixel_frames_to_latent_frames() -> None:
    fr = np.empty((17, 128, 128, 3), np.uint8)
    fr[:] = COLOUR
    fr[9, 0:32, 0:32] = SIGNER  # pixel frame 9 belongs to latent frame 2 (pixel frames 9..16)
    m = bg_token_masks.clip_masks(fr, COLOUR, num_latent=3, cond_idxs=[9], diff=24, gap=16, area=1000)
    assert m["frames"][2, 0, 0] and not m["frames"][:2, 0, 0].any()
    assert m["cond"][0, 0, 0]
    assert m["glitch_blobs"] == 0  # a single blob is the largest one, never a glitch


def test_mask_script_footprint_is_the_union_without_a_ring() -> None:
    fr = _frames()
    fr[3, 0:32, 0:32] = SIGNER  # one extra token in one frame joins the footprint; nothing around it does
    m = bg_token_masks.clip_masks(fr, COLOUR, num_latent=3, cond_idxs=[0], diff=24, gap=16, area=1)
    assert torch.equal(m["mask"], m["frames"].any(0) | m["cond"].any(0))
    assert m["mask"].sum() == 4 + 1


def test_footprint_selects_same_positions_in_every_block() -> None:
    blocks = TokenBlocks([(0, (2, 4, 4), "target"), (32, (1, 4, 4), "keyframe")])
    foot = torch.zeros(2, 4, 4, dtype=torch.bool)
    foot[0, 1, 1] = True
    foot[1] = True  # all foreground
    cfg = BgDropConfig(min_foreground=0.0, min_keep_frac=0.0)
    idx, stats = blocks.keep_indices(foot, cfg, 48)
    assert stats["tokens"] == 48 and idx.shape == (2, 48)  # row 1 keeps everything, so the batch keeps 48
    idx0, _ = blocks.keep_indices(foot[:1], cfg, 48)
    per_block = [sorted(int(i) % 16 for i in idx0[0] if lo <= i < hi) for lo, hi in ((0, 16), (16, 32), (32, 48))]
    assert per_block == [[5], [5], [5]]  # (1, 1) as stored, no ring, at the same position in every block


def test_footprint_without_foreground_keeps_everything() -> None:
    blocks = TokenBlocks([(0, (1, 4, 4), "target")])
    idx, stats = blocks.keep_indices(torch.zeros(1, 4, 4, dtype=torch.bool), BgDropConfig(), 16)
    assert idx.shape == (1, 16) and stats["not_cutout"] == 1


def test_footprint_must_cover_the_sequence() -> None:
    with pytest.raises(AssertionError):
        TokenBlocks([(0, (1, 4, 4), "target")]).keep_indices(torch.ones(1, 4, 4, dtype=torch.bool), BgDropConfig(), 32)


def test_config_rejects_the_removed_training_time_rule() -> None:
    for stale in ({"dilate": 1}, {"tau": 2.0}, {"source": "latent"}, {"target_mask": "union"}):
        with pytest.raises(ValidationError):
            BgDropConfig(**stale)


def _flat_block(
    frames: int, g: int, ch: int, fg: list[tuple[int, int, int]], seed: int, noise: float = 0.01
) -> torch.Tensor:
    """``[ch, frames, g, g]`` flat background (own colour per seed, *noise*) with unit-offset foreground cells."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(ch, 1, 1, 1, generator=gen) + noise * torch.randn(ch, frames, g, g, generator=gen)
    for f, r, c in fg:
        x[:, f, r, c] += 1.0
    return x


def test_segment_keep_unions_each_reference_over_its_own_frames() -> None:
    g, ch = 8, 16
    a = _flat_block(2, g, ch, [(0, 2, 2), (1, 5, 4)], seed=0)  # one reference, two frames
    b = _flat_block(1, g, ch, [(0, 3, 6)], seed=1)  # another, another background colour
    empty = _flat_block(1, g, ch, [], seed=2)  # no foreground: kept whole
    block = torch.cat([a, b, empty], dim=1)  # [C, 4, g, g]
    tokens = block.permute(1, 2, 3, 0).reshape(1, -1, ch)
    seg = torch.tensor([[0, 0, 1, 2]])
    keep, _ = segment_keep(tokens, seg, (g, g), SamplingDropConfig(), min_foreground=0.01)
    keep = keep.view(4, g, g)
    union_a = {(2, 2), (5, 4)}
    for f in (0, 1):
        assert {tuple(rc) for rc in keep[f].nonzero().tolist()} == union_a
    assert {tuple(rc) for rc in keep[2].nonzero().tolist()} == {(3, 6)}
    assert bool(keep[3].all())


def test_bg_drop_with_references_keeps_each_references_own_foreground_and_whole_faces() -> None:
    rows = []
    for i in range(2):
        lat = _latents(i)
        ref = torch.cat(  # noise-free: 4 channels are too few for the latent rule's noise statistics
            [
                _flat_block(2, H, CH, [(0, 1, 1), (1, 2, 2)], 10 + i, 0.0),
                _flat_block(1, H, CH, [(0, 1, 2)], 20 + i, 0.0),
            ],
            dim=1,
        )
        lat.update(
            bg_mask=_one_hot(0, 0),
            bg_mask_valid=True,
            icl_ref_latents=ref,
            icl_ref_times=torch.tensor([[1.0, 9.0], [9.0, 17.0], [17.0, 25.0]]),
            icl_ref_segments=torch.tensor([0, 0, 1]),
            icl_face_latents=torch.randn(CH, 1, 2, 2),
            icl_face_times=torch.tensor([[1.0, 9.0]]),
            icl_face_box=torch.tensor([32.0, 0.0, 96.0, 64.0]),
        )
        rows.append({"latents": lat, "conditions": _conditions(i), "idx": i})
    config = KeyframeConditioningConfig(
        cond_dropout_p=0.0,
        bg_drop={"min_foreground": 0.0, "min_keep_frac": 0.0},
        in_context={"faces": {"pairing_file": "unused.json", "root": "unused"}},
    )
    strategy = KeyframeConditioningStrategy(config)
    inputs = strategy.prepare_training_inputs(default_collate(rows), UniformTimestepSampler())
    # target 1 per frame + keyframe 1, references 2 cells x 2 frames + 1, the face crop's 4 tokens whole
    assert inputs.video.latent.shape[1] == FR + 1 + 5 + 4


CH, FR, H, W = 4, 3, 4, 4


def _latents(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "latents": torch.randn(CH, FR, H, W, generator=g),
        "num_frames": FR,
        "height": H,
        "width": W,
        "fps": 25.0,
        "cond_frame_idxs": [3, 7],
        "cond_latents": torch.randn(2, CH, 1, H, W, generator=g),
        "dataset": "bobsl",
        "glosses": json.dumps(["cat"]),
        "gloss_latent_mask": torch.tensor([0.0, 1.0, 0.0]),
    }


def _conditions(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "video_prompt_embeds": torch.randn(5, 8, generator=g),
        "audio_prompt_embeds": torch.randn(5, 8, generator=g),
        "prompt_attention_mask": torch.ones(5, dtype=torch.bool),
        "prompt": f"clip {seed}",
    }


def _one_hot(r: int, c: int) -> torch.Tensor:
    m = torch.zeros(H, W, dtype=torch.bool)
    m[r, c] = True
    return m


def test_sibling_keyframe_brings_its_own_footprint() -> None:
    rows = []
    for i, (own, sib, valid) in enumerate((((0, 0), (3, 3), True), ((1, 1), (2, 2), False))):
        lat = _latents(i)
        lat.update(bg_mask=_one_hot(*own), bg_mask_valid=True, sibling_bg_mask=_one_hot(*sib),
                   sibling_cond_latent=lat["cond_latents"][0].clone(), sibling_cond_valid=valid)  # fmt: skip
        rows.append({"latents": lat, "conditions": _conditions(i), "idx": i})
    batch = default_collate(rows)
    config = KeyframeConditioningConfig(
        cond_dropout_p=0.0, cross_clip_cond_p=1.0, bg_drop={"min_foreground": 0.0, "min_keep_frac": 0.0}
    )
    strategy = KeyframeConditioningStrategy(config)
    assert strategy.get_dataset_options()["bg_masks"]
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    pos = inputs.video.positions  # [B, 3, K, 2]: (t, y, x) start/end in pixels
    cells = [{(int(pos[b, 1, k, 0]) // 32, int(pos[b, 2, k, 0]) // 32) for k in range(pos.shape[2])} for b in range(2)]
    assert cells[0] == {(0, 0), (3, 3)}  # own footprint + the sibling keyframe's clip
    assert (1, 1) in cells[1]  # no sibling: its own footprint, topped up to the batch's token count
    assert inputs.video.latent.shape[1] == 2 * (FR + 1)  # two positions in each of the 3 frames + the keyframe
    assert strategy.bg_drop_stats["no_mask"] == 0


def test_own_keyframe_mask_is_the_keyframes_silhouette_and_leaves_the_target_its_footprint() -> None:
    rows = []
    for i in range(2):
        lat = _latents(i)
        sibling = _flat_block(1, H, CH, [(0, 2, 3)], 30 + i, 0.0)  # noise-free: the latent rule needs it with 4 channels
        lat.update(bg_mask=_one_hot(0, 0), bg_mask_valid=True, sibling_bg_mask=_one_hot(3, 3),
                   sibling_cond_latent=sibling, sibling_cond_valid=True)  # fmt: skip
        rows.append({"latents": lat, "conditions": _conditions(i), "idx": i})
    config = KeyframeConditioningConfig(
        cond_dropout_p=0.0,
        cross_clip_cond_p=1.0,
        outside_gloss_cond_p=1.0,
        bg_drop={"min_foreground": 0.0, "min_keep_frac": 0.0, "keyframe": "own"},
    )
    strategy = KeyframeConditioningStrategy(config)
    inputs = strategy.prepare_training_inputs(default_collate(rows), UniformTimestepSampler())
    pos = inputs.video.positions
    window_end = FR * 8 / 25.0
    for b in range(2):
        target = {(int(pos[b, 1, k, 0]) // 32, int(pos[b, 2, k, 0]) // 32) for k in range(pos.shape[2]) if pos[b, 0, k, 0] < window_end}
        keyframe = {(int(pos[b, 1, k, 0]) // 32, int(pos[b, 2, k, 0]) // 32) for k in range(pos.shape[2]) if pos[b, 0, k, 0] >= window_end}
        assert target == {(0, 0)}  # its own footprint only: no sibling clip footprint (3, 3)
        assert keyframe == {(2, 3)}  # the keyframe's own silhouette
    assert inputs.video.latent.shape[1] == FR + 1


def test_row_without_a_footprint_keeps_every_token() -> None:
    rows = []
    for i in range(2):
        lat = _latents(i)
        lat.update(bg_mask=_one_hot(0, 0) if i == 0 else torch.ones(H, W, dtype=torch.bool), bg_mask_valid=i == 0)
        rows.append({"latents": lat, "conditions": _conditions(i), "idx": i})
    config = KeyframeConditioningConfig(cond_dropout_p=0.0, bg_drop={"min_foreground": 0.0})
    strategy = KeyframeConditioningStrategy(config)
    inputs = strategy.prepare_training_inputs(default_collate(rows), UniformTimestepSampler())
    assert inputs.video.latent.shape[1] == (FR + 1) * H * W  # the batch runs at its largest footprint: everything
    assert strategy.bg_drop_stats["no_mask"] == 1



def test_full_frame_step_is_a_fixed_share_of_steps() -> None:
    draws = [full_frame_step(s, 0.25) for s in range(20000)]
    assert abs(sum(draws) / len(draws) - 0.25) < 0.01
    assert draws == [full_frame_step(s, 0.25) for s in range(20000)]  # same on every rank, micro-batch and resume
    assert not any(full_frame_step(s, 0.0) for s in range(100))
    assert all(full_frame_step(s, 1.0) for s in range(100))
    assert BgDropConfig().full_frame_p == 0.0  # off unless a config sets it (phase 1 unchanged)


def test_full_frame_step_keeps_every_token_and_eval_still_drops() -> None:
    rows = []
    for i in range(2):
        lat = _latents(i)
        lat.update(bg_mask=_one_hot(i, i), bg_mask_valid=True)
        rows.append({"latents": lat, "conditions": _conditions(i), "idx": i})
    batch = default_collate(rows)
    config = KeyframeConditioningConfig(
        cond_dropout_p=0.0, bg_drop={"min_foreground": 0.0, "min_keep_frac": 0.0, "full_frame_p": 0.5}
    )
    strategy = KeyframeConditioningStrategy(config)
    full = next(s for s in range(100) if full_frame_step(s, 0.5))
    drop = next(s for s in range(100) if not full_frame_step(s, 0.5))
    strategy.opt_step = full
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    assert inputs.video.latent.shape[1] == (FR + 1) * H * W  # the whole frame in every block
    assert strategy.bg_drop_stats["full_frame"] == 1
    strategy.opt_step = drop
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    assert inputs.video.latent.shape[1] == FR + 1  # one footprint cell per frame + the keyframe
    strategy.opt_step = None  # outside the training loop (validation, tests): never full-frame
    assert strategy.prepare_training_inputs(batch, UniformTimestepSampler()).video.latent.shape[1] == FR + 1


def test_dataset_attaches_masks_and_falls_back(tmp_path: Path) -> None:
    for i, name in enumerate(["vid/a.pt", "vid/b.pt"]):
        for src, payload in (("latents", _latents(i)), ("conditions", _conditions(i))):
            path = tmp_path / src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
    (tmp_path / "bg_masks" / "vid").mkdir(parents=True)
    torch.save({"mask": _one_hot(2, 1)}, tmp_path / "bg_masks" / "vid" / "a.pt")
    ds = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], bg_masks=True)
    by_name = {ds.rel_path(i): ds[i]["latents"] for i in range(len(ds))}
    assert by_name["vid/a.pt"]["bg_mask_valid"] and torch.equal(by_name["vid/a.pt"]["bg_mask"], _one_hot(2, 1))
    assert not by_name["vid/b.pt"]["bg_mask_valid"] and by_name["vid/b.pt"]["bg_mask"].all()


def _sampler_state(keyframe_block: bool) -> SimpleNamespace:
    """A target of FR frames on the 4 x 4 grid; the clean keyframe (appended block, or frame 0 held in place) is a
    flat background with a 2 x 2 signer at tokens (1..2, 1..2); every other target token is noise."""
    g = torch.Generator().manual_seed(0)
    hw = H * W
    n = FR * hw + (hw if keyframe_block else 0)
    latent = torch.randn(1, n, CH, generator=g)
    clean = torch.zeros(hw, CH)  # exactly flat: on a 4 x 4 grid the border is too small for a noisy median
    clean.view(H, W, CH)[1:3, 1:3] = 5.0
    denoise = torch.ones(1, n, 1)
    s0 = FR * hw if keyframe_block else 0
    latent[0, s0 : s0 + hw] = clean
    denoise[0, s0 : s0 + hw] = 0.0
    return SimpleNamespace(latent=latent, denoise_mask=denoise)


@pytest.mark.parametrize("keyframe_block", [True, False])
def test_sampler_plan_keeps_the_dilated_silhouette_and_the_exact_keyframe(keyframe_block: bool) -> None:
    hw = H * W
    den = TokenDropDenoiser(None, None, SamplingDropConfig(rings=1, min_keep_frac=0.0), (FR, H, W))
    den._plan(_sampler_state(keyframe_block))
    idx = set(den.keep_idx[0].tolist())
    signer = {r * W + c for r in (1, 2) for c in (1, 2)}
    ring = set(range(hw))  # one ring around the central 2 x 2 fills the 4 x 4 grid
    for f in range(1, FR):  # generated target frames: the silhouette + 1 ring
        assert {i - f * hw for i in idx if f * hw <= i < (f + 1) * hw} == ring
    if keyframe_block:
        assert {i - FR * hw for i in idx if i >= FR * hw} == signer  # the clean keyframe keeps its exact mask
        assert den.stats["target_mask_source"] == "keyframe_block"
    else:
        assert {i for i in idx if i < hw} == signer  # frame 0 held clean keeps its exact mask
        assert den.stats["target_mask_source"] == "frame0"
    assert den.fill.shape == (1, 1, CH) and den.fill.abs().max() < 0.1  # the flat background latent


def test_sampler_plan_without_a_clean_keyframe_drops_nothing() -> None:
    state = SimpleNamespace(latent=torch.randn(1, FR * H * W, CH), denoise_mask=torch.ones(1, FR * H * W, 1))
    den = TokenDropDenoiser(None, None, SamplingDropConfig(), (FR, H, W))
    den._plan(state)
    assert den.keep_idx.shape == (1, FR * H * W) and den.stats["target_mask_source"] is None and den.fill is None


FACE = {"box": [224.0, 200.0, 288.0, 280.0], "score": 0.9}  # a 512 cutout's frame-0 SCRFD box


def test_prior_tokens_place_the_prior_by_the_face_box() -> None:
    keep = prior_tokens(FACE, 20, False, 0.5)
    assert np.array_equal(keep, reach_common.reach_tokens(reach_prior(20, False)[0], np.array(FACE["box"])))
    assert not keep[0, 0] and not keep[0, -1] and keep[-1, 4:12].all()  # top corners dropped, signing space kept
    moved = prior_tokens({**FACE, "box": [264.0, 200.0, 328.0, 280.0]}, 20, False, 0.5)  # 40 px to the right
    cols = np.arange(16)
    assert (moved * cols).sum() / moved.sum() > (keep * cols).sum() / keep.sum() + 0.5


def test_prior_tokens_never_keep_padding_and_fall_back_to_every_content_token() -> None:
    padded = {**FACE, "content": [171, 0, 341, 512]}  # a YouTube-BSL track crop, padded on top
    keep = prior_tokens(padded, 20, False, 0.5)
    assert not keep[:5].any()  # token rows 0-4 (px 0-159) lie wholly in the padding
    assert np.array_equal(keep[6:], prior_tokens(FACE, 20, False, 0.5)[6:])
    for face in ({"box": None, "score": 0.0, "content": [171, 0, 341, 512]}, {**padded, "score": 0.3}):
        fallback = prior_tokens(face, 20, False, 0.5)  # no face, or one below min_score: every content token
        assert not fallback[:5].any() and fallback[5:].all()
    assert prior_tokens(None, 20, False, 0.5).all()


def test_dataset_serves_the_prior_from_face_entries(tmp_path: Path) -> None:
    for i, name in enumerate(["vid/a.pt", "vid/b.pt"]):
        for src, payload in (("latents", _latents(i)), ("conditions", _conditions(i))):
            path = tmp_path / src / name
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
    face = {"box": [56.0, 50.0, 72.0, 70.0], "score": 0.9, "content": [0, 0, 128, 128]}  # on the 4 x 4 grid
    (tmp_path / "bg_faces").mkdir()
    (tmp_path / "bg_faces" / "shard_000of001.json").write_text(json.dumps({"faces": {"vid/a.pt": face}}))
    ds = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], bg_masks=True, bg_prior=PriorRule(20, False, 0.5))
    by_name = {ds.rel_path(i): ds[i]["latents"] for i in range(len(ds))}
    expected = torch.from_numpy(prior_tokens(face, 20, False, 0.5, size=128))
    assert by_name["vid/a.pt"]["bg_mask_valid"] and torch.equal(by_name["vid/a.pt"]["bg_mask"], expected)
    assert not by_name["vid/b.pt"]["bg_mask_valid"] and by_name["vid/b.pt"]["bg_mask"].all()


def test_prior_rule_tops_up_rows_with_the_nearest_ring() -> None:
    foot = torch.zeros(2, H, W, dtype=torch.bool)
    foot[0, :3] = True  # 12 tokens set the batch's length
    foot[1, 1, 1] = True
    blocks = TokenBlocks([(0, (1, H, W), "target")])
    idx, _ = blocks.keep_indices(foot, BgDropConfig(rule="prior", min_keep_frac=0.0), H * W)
    ring = {r * W + c for r in range(3) for c in range(3)}  # (1, 1) and its 8 neighbours
    assert idx.shape == (2, 12) and ring <= set(idx[1].tolist())


def test_sampler_plan_keeps_the_prior_in_every_block() -> None:
    hw = H * W
    keep = _one_hot(1, 1) | _one_hot(2, 2)
    den = TokenDropDenoiser(None, None, SamplingDropConfig(rule="prior", min_keep_frac=0.0), (FR, H, W), keep)
    den._plan(_sampler_state(keyframe_block=True))
    assert den.keep_idx[0].tolist() == [b * hw + i for b in range(FR + 1) for i in (1 * W + 1, 2 * W + 2)]
    assert den.fill.abs().max() < 0.1  # dropped tokens still decode to the keyframe's background


def test_sampling_takes_the_checkpoint_prior_settings(tmp_path: Path) -> None:
    md = {"bg_drop": json.dumps(BgDropConfig(rule="prior", prior_k=50, prior_mirror=True).model_dump())}
    cfg = sampling_config(md)
    assert (cfg.rule, cfg.prior_k, cfg.prior_mirror, cfg.rings) == ("auto", 50, True, 3)
    assert sampling_config({}, rule="prior").rule == "prior"
    png = tmp_path / "signer.png"
    with pytest.raises(FileNotFoundError, match=r"face_boxes\.py"):
        keyframe_keep(png, cfg)
    (tmp_path / "bg_faces.json").write_text(json.dumps({"faces": {"signer.png": FACE}}))
    assert torch.equal(keyframe_keep(png, cfg), torch.from_numpy(prior_tokens(FACE, 50, True, 0.5)))
    cut = tmp_path / "s__gray.png"
    (tmp_path / "records.json").write_text(json.dumps({"s": {"bg_colour": "gray"}}))
    faces = {"signer.png": FACE, "s__gray.png": FACE, "empty__gray.png": {"box": None, "score": 0.0}}
    (tmp_path / "bg_faces.json").write_text(json.dumps({"faces": faces}))
    assert keyframe_keep(cut, cfg) is None
    assert keyframe_keep(tmp_path / "empty__gray.png", cfg).all()
    faces["side_padded.png"] = {"box": None, "score": 0.0, "content": [0, 96, 512, 320]}
    (tmp_path / "bg_faces.json").write_text(json.dumps({"faces": faces}))
    keep = keyframe_keep(tmp_path / "side_padded.png", cfg)  # no face: the padded sides are still dropped
    assert not keep[:, :3].any() and not keep[:, 13:].any() and keep[:, 3:13].all()
    assert keyframe_keep(png, replace(cfg, rule="silhouette")) is None


def test_keyframe_is_cutout(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text(
        json.dumps({"mona": {"bg_colour": "gray"}, "s1__x.png": {"bg_colour": "cyan"}})
    )
    assert keyframe_is_cutout(tmp_path / "mona__gray.png")
    assert keyframe_is_cutout(tmp_path / "s1__x.png") is False
    assert keyframe_is_cutout(tmp_path / "s1__cyan.png") is False
    assert not keyframe_is_cutout(tmp_path / "mona__raw.png")
    assert not keyframe_is_cutout(tmp_path / "mona__purple.png")
    assert not keyframe_is_cutout(tmp_path / "plain.png")
    (tmp_path / "records.json").write_text(json.dumps({"sig__frame1__green.png": {"bg_colour": "green"}}))
    assert keyframe_is_cutout(tmp_path / "sig__frame1__green.png")
