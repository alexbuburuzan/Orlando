"""In-context references: store index, per-clip draws, length bucketing, appended geometry."""

import json
import random
from pathlib import Path

import pytest
import torch
from torch.utils.data import default_collate

from ltx_core.components.patchifiers import VideoLatentPatchifier
from ltx_core.conditioning.types.in_context_reference_cond import (
    VideoConditionByInContextReference,
    reference_positions,
    reference_time_bounds,
    warp_time_bounds,
)
from ltx_core.tools import VideoLatentTools
from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape
from ltx_trainer import datasets
from ltx_trainer.datasets import ICLItem, InContextBatchSampler, InContextOptions, PrecomputedDataset, ReferenceIndex
from ltx_trainer.timestep_samplers import UniformTimestepSampler
from ltx_trainer.training_strategies.keyframe_conditioning import (
    FaceReferenceConfig,
    FixedDraw,
    InContextConfig,
    KeyframeConditioningConfig,
    KeyframeConditioningStrategy,
)

C, F, H, W, K, L, D = 4, 3, 4, 4, 2, 5, 8
HW = H * W
SHIFT = 40  # the stored caption shift of every fixture clip (pixel frames)
REF_H = REF_W = 2  # the reference panel is half the target's resolution
SCALE = SpatioTemporalScaleFactors(8, 32, 32)


def _latents(
    seed: int, glosses: list[str], spans: list[list[int]], dataset: str = "bobsl", targets: list[bool] | None = None
) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        **({"gloss_targets": json.dumps(targets)} if targets is not None else {}),
        "latents": torch.randn(C, F, H, W, generator=g),
        "num_frames": F,
        "height": H,
        "width": W,
        "fps": 25.0,
        "cond_frame_idxs": [3, 7],
        "cond_latents": torch.randn(K, C, 1, H, W, generator=g),
        "dataset": dataset,
        "glosses": json.dumps(glosses),
        "gloss_frame_spans": json.dumps(spans),
        "gloss_latent_mask": torch.tensor([0.0, 1.0, 0.0]),
    }


def _conditions(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    out = {
        "video_prompt_embeds": torch.randn(L, D, generator=g),
        "audio_prompt_embeds": torch.randn(L, D, generator=g),
        "prompt_attention_mask": torch.ones(L, dtype=torch.bool),
    }
    for value, mode in enumerate(("placeholder", "extra_placeholder"), start=3):
        out[f"icl_{mode}_prompt_embeds"] = torch.full((L - 1, D), float(value))
        out[f"icl_{mode}_attention_mask"] = torch.ones(L - 1, dtype=torch.bool)
        out[f"icl_{mode}_prompt"] = f"{mode} caption"
        out[f"shift_icl_{mode}_prompt_embeds"] = torch.full((L - 1, D), float(value) + SHIFT)
        out[f"shift_icl_{mode}_attention_mask"] = torch.ones(L - 1, dtype=torch.bool)
        out[f"shift_icl_{mode}_prompt"] = f"{mode} caption shifted"
    # The shifted twin of the plain caption: every frame number moved by SHIFT.
    out["shift_video_prompt_embeds"] = torch.full((L - 2, D), float(SHIFT))
    out["shift_prompt_attention_mask"] = torch.ones(L - 2, dtype=torch.bool)
    out["shift_prompt"] = f"clip {seed} shifted"
    out["shift_frames"] = SHIFT
    out["prompt_seq_len"] = L
    out["prompt"] = f"clip {seed}"
    return out


def _ref(gloss: str, source: str, video_id: str, frames: int, score: float) -> dict:
    return {
        "latents": torch.randn(C, frames, REF_H, REF_W),
        "gloss": gloss,
        "source": source,
        "video_id": video_id,
        "score": score,
    }


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """Two videos of two glosses; cat has a dictionary entry and two segments, dog only a segment.

    In ``b1`` cat is the target and dog a packed extra; ``legacy/`` is a one-clip leaf without ``gloss_targets``.
    """
    clips = {
        "vidA/a1.pt": _latents(1, ["cat"], [[8, 20]], targets=[True]),
        "vidA/a2.pt": _latents(2, ["dog"], [[4, 12]], targets=[False]),
        "vidB/b1.pt": _latents(3, ["cat", "dog"], [[2, 9], [12, 22]], targets=[True, False]),
        "cat/bsldict-cat.pt": _latents(4, ["cat"], [[10, 30]], dataset="bsldict", targets=[True]),
    }
    for rel, payload in clips.items():
        for src, data in (("latents", payload), ("conditions", _conditions(hash(rel) % 100))):
            path = tmp_path / src / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, path)
    for src, data in (("latents", _latents(5, ["cat"], [[8, 20]])), ("conditions", _conditions(5))):
        path = tmp_path / "legacy" / src / "vidA" / "a1.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
    refs = {
        "cat/bsldict__cat__0.pt": _ref("cat", "bsldict", "cat", 5, 0.0),
        "cat/bobsl__vidA__1.pt": _ref("cat", "bobsl", "vidA", 3, 0.9),
        "cat/bobsl__vidC__2.pt": _ref("cat", "bobsl", "vidC", 4, 0.8),
        "dog/bobsl__vidB__3.pt": _ref("dog", "bobsl", "vidB", 3, 0.7),
    }
    for rel, payload in refs.items():
        path = tmp_path / "ref_latents" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
    return tmp_path


@pytest.fixture(autouse=True)
def _no_signbank(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The fixture's dictionary gloss ``cat`` is a real SignBank id; only the SignBank test keeps the list."""
    if "signbank" not in request.node.name:
        monkeypatch.setattr(datasets, "SIGNBANK_IDS", frozenset())


def test_signbank_is_never_a_training_clip_or_reference(store: Path) -> None:
    assert "cat" in datasets.SIGNBANK_IDS
    index = ReferenceIndex.load(store / "ref_latents")
    assert not any(e.source == "bsldict" for es in index.entries.values() for e in es)
    assert ReferenceIndex.load(store / "ref_latents", keep_signbank=True).eligible("cat", "vidA")[0]
    ds = PrecomputedDataset(str(store), ["latents", "conditions"])
    assert not any(ds.rel_path(i).startswith("cat/") for i in range(len(ds)))


def test_reference_index_excludes_own_video_and_prefers_dictionary(store: Path) -> None:
    index = ReferenceIndex.load(store / "ref_latents")
    assert (store / "ref_latents" / "index.json").is_file()
    dictionary, segments = index.eligible("cat", "vidA")
    assert [e.path for e in dictionary] == ["cat/bsldict__cat__0.pt"]
    assert [e.path for e in segments] == ["cat/bobsl__vidC__2.pt"]  # vidA's own segment is out
    assert index.fixed("cat", "cat").source == "bobsl"
    assert index.fixed("dog", "vidB") is None  # dog's only segment is from vidB
    rng = random.Random(0)
    picks = {ReferenceIndex.choose(dictionary, segments, rng, 0.5).source for _ in range(50)}
    assert picks == {"bsldict", "bobsl"}
    assert ReferenceIndex.choose(dictionary, [], rng, 0.0).source == "bsldict"
    assert ReferenceIndex.choose([], segments, rng, 1.0).source == "bobsl"
    # Cached index round-trips.
    again = ReferenceIndex.load(store / "ref_latents")
    assert again._by_path == index._by_path


def test_dataset_attaches_references_and_swaps_caption(store: Path) -> None:
    opts = InContextOptions(
        reference_spots="all", max_ref_frames=None, reference_p=1.0, dict_p=1.0, drop_first_latent=True
    )
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    item = ICLItem(idx["vidB/b1.pt"], ("cat/bsldict__cat__0.pt", "dog/bobsl__vidB__3.pt"))
    sample = dataset[item]
    lat, cond = sample["latents"], sample["conditions"]
    assert lat["icl_ref_latents"].shape == (C, (5 - 1) + (3 - 1), REF_H, REF_W)
    assert lat["icl_ref_times"].shape == (6, 2)
    # The first reference is stretched onto [2, 10), the second onto [12, 23).
    assert lat["icl_ref_times"][0, 0].item() == pytest.approx(2.0)
    assert lat["icl_ref_times"][3, 1].item() == pytest.approx(10.0)
    assert lat["icl_ref_times"][4, 0].item() == pytest.approx(12.0)
    assert lat["icl_ref_times"][5, 1].item() == pytest.approx(23.0)
    assert torch.all(cond["video_prompt_embeds"][-(L - 1) :] == 3.0)
    assert cond["video_prompt_embeds"].shape == (L, D)
    assert not cond["prompt_attention_mask"][0]
    assert not any(k.startswith("icl_") for k in cond)
    assert sample["idx"] == idx["vidB/b1.pt"]
    assert dataset.icl_length(item) == 6

    plain = dataset[idx["vidB/b1.pt"]]
    assert "icl_ref_latents" not in plain["latents"]
    assert not any(k.startswith("icl_") for k in plain["conditions"])
    assert plain["conditions"]["prompt_attention_mask"].all()

    # Fixed draws: dictionary first; a spot without an eligible reference makes the clip text-only.
    fixed = dataset.fixed_item(idx["vidA/a1.pt"])
    assert isinstance(fixed, ICLItem)
    assert fixed.refs == ("cat/bsldict__cat__0.pt",)
    assert dataset.fixed_item(idx["vidB/b1.pt"]) == idx["vidB/b1.pt"]  # dog has no reference outside vidB
    assert isinstance(dataset.fixed_item(idx["cat/bsldict-cat.pt"]), ICLItem)  # the dictionary clip takes a segment


def test_sampler_buckets_by_source_and_length(store: Path) -> None:
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.8, dict_p=0.5)
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    sampler = InContextBatchSampler(dataset, batch_size=1, seed=3)
    seen_refs, seen_lengths = set(), set()
    for _ in range(20):
        for batch in sampler:
            assert len(batch) == 1
            item = batch[0]
            seen_refs.add(not isinstance(item, int))
            seen_lengths.add(dataset.icl_length(item))
            collated = default_collate([dataset[i] for i in batch])
            if not isinstance(item, int):
                assert collated["latents"]["icl_ref_latents"].shape[2] == dataset.icl_length(item)
    assert seen_refs == {False, True}
    assert seen_lengths > {0}

    # Same seed and epoch -> same draws on every rank; a batch never mixes lengths or sources.
    a, b = InContextBatchSampler(dataset, 2, seed=5), InContextBatchSampler(dataset, 2, seed=5)
    assert list(a) == list(b)
    for batch in InContextBatchSampler(dataset, 2, seed=7):
        lengths = {dataset.icl_length(i) for i in batch}
        sources = {dataset.get_sample_meta()[i if isinstance(i, int) else i.clip].dataset for i in batch}
        assert len(lengths) == 1
        assert len(sources) == 1


def test_sibling_buckets_keep_rows_without_a_sibling_keyframe_apart(store: Path) -> None:
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.5, dict_p=0.5, sibling_buckets=True)
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    n = len(dataset)
    dataset._sibling_groups = [[i, (i + 1) % n] if i % 2 else [i] for i in range(n)]  # odd clips have a sibling
    dataset._windows, dataset._window_units = [None] * n, [str(i) for i in range(n)]
    sampler = InContextBatchSampler(dataset, 2, seed=11)
    batches = [b for _ in range(10) for b in sampler]
    assert batches
    for batch in batches:
        assert len({(i if isinstance(i, int) else i.clip) % 2 for i in batch}) == 1


def test_fast_forward_continues_the_data_order_across_epochs(store: Path) -> None:
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.5, dict_p=0.5)

    def batches(skip: int) -> list:
        dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
        sampler = InContextBatchSampler(dataset, 2, seed=11)
        if skip:
            sampler.fast_forward(skip)
        return [b for _ in range(8) for b in sampler]

    full = batches(0)
    per_epoch = len(full) // 8
    assert per_epoch >= 1
    for skip in (1, per_epoch, per_epoch + 1, 3 * per_epoch - 1):  # inside, at the end of, and past epochs
        assert batches(skip)[: len(full) - 3 * per_epoch] == full[skip : skip + len(full) - 3 * per_epoch]


def test_fast_forward_resumes_every_rank_where_it_stopped(store: Path) -> None:
    """Under accelerate's per-rank sharding, skipping step x accum x ranks batches resumes each rank's own stream."""
    from accelerate.data_loader import BatchSamplerShard

    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.5, dict_p=0.5)
    ranks, accum, steps_done = 2, 1, 1  # batch size 1: 4 batches per epoch, so the skip stays inside epoch 0

    def stream(rank: int, skip: int) -> list:
        sampler = InContextBatchSampler(PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts), 1, seed=3)
        if skip:
            sampler.fast_forward(skip)
        shard = BatchSamplerShard(sampler, num_processes=ranks, process_index=rank)
        return [b for _ in range(6) for b in shard]

    for rank in range(ranks):
        full, resumed = stream(rank, 0), stream(rank, steps_done * accum * ranks)
        assert resumed == full[steps_done * accum : steps_done * accum + len(resumed)]
        assert len(resumed) >= 8


def test_process_pool_scan_and_caches_match_the_serial_read(store: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.5, dict_p=0.5)

    def build() -> tuple[list, list]:
        dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts, sibling_cond_frames=True)
        return dataset.get_sample_meta(), dataset._sibling_groups

    serial = build()
    for name in (datasets.META_CACHE_NAME, datasets.SIBLING_CACHE_NAME):
        (store / "latents" / name).unlink()
    monkeypatch.setattr(datasets, "SCAN_SERIAL_BELOW", 0)
    assert build() == serial  # worker processes, caches rebuilt
    monkeypatch.setattr(datasets, "_read_meta_fields", None)  # a second build reads the caches only
    monkeypatch.setattr(datasets, "_read_sibling_fields", None)
    assert build() == serial


def test_time_bounds_cover_span_exactly() -> None:
    t = reference_time_bounds(4, (10, 25), 8, drop_first_latent=True)
    assert t.shape == (3, 2)
    assert t[0, 0].item() == pytest.approx(10.0)
    assert t[-1, 1].item() == pytest.approx(26.0)
    assert torch.all(t[1:, 0] == t[:-1, 1])  # contiguous
    kept = reference_time_bounds(4, (10, 25), 8, drop_first_latent=False)
    assert kept.shape == (4, 2)
    assert kept[0, 0].item() == pytest.approx(10.0)
    assert kept[0, 1].item() < kept[1, 0].item() + 1e-6  # latent 0 is one pixel frame wide, then contiguous


def _batch_with_refs(store: Path) -> dict:
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=1.0, dict_p=1.0)
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    # Both rows append the same 3-frame reference (vidC, 4 latents minus latent 0) at different spans.
    items = [
        ICLItem(idx["vidA/a1.pt"], ("cat/bobsl__vidC__2.pt",)),
        ICLItem(idx["cat/bsldict-cat.pt"], ("cat/bobsl__vidC__2.pt",)),
    ]
    return default_collate([dataset[i] for i in items])


def test_strategy_appends_reference_block_below_the_frame(store: Path) -> None:
    config = KeyframeConditioningConfig(in_context=InContextConfig(reference_p=1.0))
    strategy = KeyframeConditioningStrategy(config)
    strategy.video_scale_factors = SCALE
    batch = _batch_with_refs(store)
    fixed = FixedDraw(sigma=torch.tensor([0.3, 0.8]), noise=torch.randn(2, C, F, H, W))
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler(), fixed=fixed)
    n_ref = 3 * REF_H * REF_W
    seq = F * HW + HW + n_ref
    assert inputs.video.latent.shape[1] == seq
    ref_pos = inputs.video.positions[:, :, -n_ref:]
    assert torch.all(inputs.video.timesteps[:, -n_ref:] == 0)
    assert torch.all(inputs.video_loss_mask[:, -n_ref:] == 0)
    assert torch.all(inputs.video.keyframes_mask[:, -n_ref:] == 0)
    # Below the frame: height axis starts at the target's pixel height, scaled to its extent.
    assert ref_pos[0, 1, :, 0].min().item() == pytest.approx(H * 32)
    assert ref_pos[0, 1, :, 1].max().item() == pytest.approx(2 * H * 32)
    assert ref_pos[0, 2, :, 1].max().item() == pytest.approx(W * 32)
    # Time axis: the first row's reference spans [8, 21) pixel frames -> seconds.
    assert ref_pos[0, 0, :, 0].min().item() == pytest.approx(8 / 25)
    assert ref_pos[0, 0, :, 1].max().item() == pytest.approx(21 / 25)
    assert strategy.get_checkpoint_metadata()["in_context_y_offset_px"] == "height"

    # Inference builds the same tokens and positions from the same reference.
    patchifier = VideoLatentPatchifier(patch_size=1)
    tools = VideoLatentTools(
        patchifier=patchifier,
        target_shape=VideoLatentShape(batch=1, channels=C, frames=F, height=H, width=W),
        fps=25.0,
        scale_factors=SCALE,
    )
    state = tools.create_initial_state(device="cpu", dtype=torch.float32)
    ref = batch["latents"]["icl_ref_latents"][:1]
    item = VideoConditionByInContextReference(ref, batch["latents"]["icl_ref_times"][0], H / REF_H, H * 32)
    new = item.apply_to(state, tools)
    assert torch.allclose(new.positions[:, :, -n_ref:], ref_pos[:1])
    assert torch.equal(new.clean_latent[:, -n_ref:], inputs.video.latent[:1, -n_ref:])
    assert torch.all(new.denoise_mask[:, -n_ref:] == 0)
    assert torch.all(new.keyframes_mask[:, -n_ref:] == 0)
    direct = reference_positions(
        patchifier,
        VideoLatentShape.from_torch_shape(ref.shape),
        batch["latents"]["icl_ref_times"][:1],
        SCALE,
        H / REF_H,
        H * 32,
        25.0,
        torch.device("cpu"),
    )
    assert torch.allclose(direct, ref_pos[:1])


def test_strategy_without_references_is_unchanged(store: Path) -> None:
    config = KeyframeConditioningConfig(in_context=InContextConfig())
    strategy = KeyframeConditioningStrategy(config)
    strategy.video_scale_factors = SCALE
    dataset = PrecomputedDataset(
        str(store), ["latents", "conditions"], in_context=InContextOptions(reference_spots="all", max_ref_frames=None)
    )
    batch = default_collate([dataset[0], dataset[1]])
    fixed = FixedDraw(sigma=torch.tensor([0.3, 0.8]), noise=torch.randn(2, C, F, H, W))
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler(), fixed=fixed)
    assert inputs.video.latent.shape[1] == F * HW + HW


def test_sampler_caps_reference_frames_and_carries_leftovers(store: Path) -> None:
    opts = InContextOptions(reference_spots="all", reference_p=1.0, dict_p=1.0, max_ref_frames=3)
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    sampler = InContextBatchSampler(dataset, batch_size=1, seed=1)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    for _ in range(10):
        for batch in sampler:
            assert dataset.icl_length(batch[0]) <= 3
    # vidA/a1 (cat) draws the 5-frame dictionary entry (4 kept): over the cap -> text-only, no shortest swap.
    assert sampler.draw(idx["vidA/a1.pt"], random.Random(0)) == idx["vidA/a1.pt"]
    assert dataset.fixed_item(idx["vidA/a1.pt"]) == idx["vidA/a1.pt"]
    # vidB/b1 (cat + dog) needs >= 3 + 2 frames -> over the cap even at its shortest -> text-only.
    assert dataset.fixed_item(idx["vidB/b1.pt"]) == idx["vidB/b1.pt"]

    # Leftovers are not dropped: a bucket short of a batch waits for the next epoch. Text-only draws
    # put 3 bobsl + 1 bsldict clips in two buckets; at batch 2 two epochs emit all 8 items.
    dataset = PrecomputedDataset(
        str(store),
        ["latents", "conditions"],
        in_context=InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.0),
    )
    sampler = InContextBatchSampler(dataset, batch_size=2, seed=2)
    first, second = list(sampler), list(sampler)
    assert [len(b) for b in first] == [2]
    assert sum(len(b) for b in first + second) == 2 * len(dataset)


def test_frame0_hold_is_dropped_only_while_a_keyframe_is_appended(store: Path) -> None:
    dataset = PrecomputedDataset(
        str(store), ["latents", "conditions"], in_context=InContextOptions(reference_spots="all", max_ref_frames=None)
    )
    batch = default_collate([dataset[i] for i in range(3)])
    sampler = UniformTimestepSampler()

    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(frame0_cond_p=0.0, outside_gloss_cond_p=1.0))
    strategy.video_scale_factors = SCALE
    inputs = strategy.prepare_training_inputs(batch, sampler)
    assert inputs.video.latent.shape[1] == F * HW + HW  # the keyframe block is always appended
    assert torch.all(inputs.video.timesteps[:, :HW] > 0)  # frame 0 noisy and supervised
    assert torch.all(inputs.video_loss_mask[:, :HW] > 0)

    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(frame0_cond_p=0.0, outside_gloss_cond_p=0.0))
    strategy.video_scale_factors = SCALE
    inputs = strategy.prepare_training_inputs(batch, sampler)
    assert inputs.video.latent.shape[1] == F * HW  # nothing appended -> frame 0 stays held
    assert torch.all(inputs.video.timesteps[:, :HW] == 0)
    assert torch.all(inputs.video_loss_mask[:, :HW] == 0)

    torch.manual_seed(0)
    strategy = KeyframeConditioningStrategy(KeyframeConditioningConfig(frame0_cond_p=0.5, outside_gloss_cond_p=1.0))
    strategy.video_scale_factors = SCALE
    held = [
        bool(torch.all(strategy.prepare_training_inputs(batch, sampler).video.timesteps[i, :HW] == 0))
        for _ in range(40)
        for i in range(3)
    ]
    assert 0.25 < sum(held) / len(held) < 0.75


def test_extra_reference_spots_reference_only_the_packed_extras(store: Path) -> None:
    opts = InContextOptions(reference_p=1.0, dict_p=1.0, reference_spots="extra")
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    assert dataset.reference_slots(idx["vidB/b1.pt"]) == [1]  # dog, the extra
    assert dataset.reference_slots(idx["cat/bsldict-cat.pt"]) == []  # a target-only clip never draws
    assert dataset.fixed_item(idx["cat/bsldict-cat.pt"]) == idx["cat/bsldict-cat.pt"]
    assert dataset.fixed_item(idx["vidB/b1.pt"]) == idx["vidB/b1.pt"]  # dog's only segment is from vidB
    assert dataset.reference_slots(idx["vidA/a2.pt"]) == []  # extras only: no icl_extra_placeholder caption
    assert dataset.fixed_item(idx["vidA/a2.pt"]) == idx["vidA/a2.pt"]

    item = ICLItem(idx["vidB/b1.pt"], ("dog/bobsl__vidB__3.pt",))
    sample = dataset[item]
    lat, cond = sample["latents"], sample["conditions"]
    assert lat["icl_ref_latents"].shape == (C, 3 - 1, REF_H, REF_W)  # one reference, dog's
    assert lat["icl_ref_times"][0, 0].item() == pytest.approx(12.0)  # stretched onto dog's span only
    assert lat["icl_ref_times"][-1, 1].item() == pytest.approx(23.0)
    assert torch.all(cond["video_prompt_embeds"][-(L - 1) :] == 4.0)  # icl_extra_placeholder
    assert cond["prompt"] == "extra_placeholder caption"
    assert not any(k.startswith("icl_") for k in cond)

    sampler = InContextBatchSampler(dataset, batch_size=1, seed=1)
    drawn = [b[0] for _ in range(5) for b in sampler]
    assert all(isinstance(d, int) for d in drawn)  # b1's only dog is its own video; a2 holds no target

    # A leaf without gloss_targets cannot be trained extra-only.
    legacy_opts = InContextOptions(reference_p=1.0, reference_spots="extra", root=str(store / "ref_latents"))
    legacy = PrecomputedDataset(str(store / "legacy"), ["latents", "conditions"], in_context=legacy_opts)
    with pytest.raises(ValueError, match="gloss_targets"):
        legacy.reference_slots(0)


def test_dataset_serves_the_shifted_caption_twin(store: Path) -> None:
    plain = PrecomputedDataset(str(store), ["latents", "conditions"])
    sample = plain[0]
    assert "caption_shift" not in sample["latents"]
    assert not any(k.startswith("shift_") for k in sample["conditions"])
    assert sample["conditions"]["prompt_attention_mask"].all()

    always = PrecomputedDataset(str(store), ["latents", "conditions"], caption_shift_p=1.0)
    sample = always[0]
    assert sample["latents"]["caption_shift"] == SHIFT
    assert torch.all(sample["conditions"]["video_prompt_embeds"][-(L - 2) :] == SHIFT)
    assert not sample["conditions"]["prompt_attention_mask"][:2].any()
    assert sample["conditions"]["prompt"].endswith("shifted")
    assert not any(k.startswith(("shift_", "icl_")) for k in sample["conditions"])
    never = PrecomputedDataset(str(store), ["latents", "conditions"], caption_shift_p=0.0)
    assert never[0]["latents"].get("caption_shift", 0) == 0

    # With references the shifted in-context variant is served; a text-only item takes the shifted plain caption.
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=1.0, dict_p=1.0)
    icl = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts, caption_shift_p=1.0)
    idx = {icl.rel_path(i): i for i in range(len(icl))}
    item = ICLItem(idx["vidA/a1.pt"], ("cat/bsldict__cat__0.pt",))
    sample = icl[item]
    assert sample["latents"]["caption_shift"] == SHIFT
    assert torch.all(sample["conditions"]["video_prompt_embeds"][-(L - 1) :] == 3.0 + SHIFT)
    assert torch.all(icl[idx["vidA/a1.pt"]]["conditions"]["video_prompt_embeds"][-(L - 2) :] == SHIFT)
    # A 50/50 draw serves both twins over enough samples.
    half = PrecomputedDataset(str(store), ["latents", "conditions"], caption_shift_p=0.5)
    assert {half[0]["latents"]["caption_shift"] for _ in range(40)} == {0, SHIFT}


def _two_row_batch(store: Path, shifts: tuple[int, int], with_refs: bool) -> dict:
    """The same clip twice, row i carrying caption shift ``shifts[i]``, so every difference is the shift."""
    opts = (
        InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=1.0, dict_p=1.0) if with_refs else None
    )
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    item = ICLItem(idx["vidA/a1.pt"], ("cat/bsldict__cat__0.pt",)) if with_refs else idx["vidA/a1.pt"]
    rows = []
    for s in shifts:
        sample = dataset[item]
        sample["latents"]["caption_shift"] = s
        rows.append(sample)
    return default_collate(rows)


def test_strategy_shifts_window_keyframe_and_references(store: Path) -> None:
    config = KeyframeConditioningConfig(
        caption_shift_p=1.0, frame0_cond_p=0.0, in_context=InContextConfig(reference_p=1.0)
    )
    strategy = KeyframeConditioningStrategy(config)
    strategy.video_scale_factors = SCALE
    batch = _two_row_batch(store, (0, SHIFT), with_refs=True)
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    n_ref = 4 * REF_H * REF_W
    t = inputs.video.positions[:, 0]  # [B, seq, 2] seconds
    window, keyframe, refs = t[:, : F * HW], t[:, F * HW : F * HW + HW], t[:, -n_ref:]
    # Frame 0 stays at 0 on both rows; latents 1.. of the shifted row move by SHIFT frames.
    assert torch.allclose(window[1, :HW], window[0, :HW])
    assert torch.allclose(window[1, HW:] - window[0, HW:], torch.full_like(window[1, HW:], SHIFT / 25))
    # frame0_cond_p=0 drops the frame-0 hold on the unshifted row only: a shifted row always keeps it.
    assert inputs.video_loss_mask[0, :HW].all()
    assert not inputs.video_loss_mask[1, :HW].any()
    assert torch.all(inputs.video.timesteps[1, :HW] == 0)
    # The own-clip keyframe carries its candidate index (3 or 7) plus the row's shift.
    start = (keyframe[:, 0, 0] * 25).round().long()
    assert start[0].item() in {3, 7}
    assert (start[1] - SHIFT).item() in {3, 7}
    # The reference block follows the (shifted) span it is aligned with.
    assert torch.allclose(refs[1] - refs[0], torch.full_like(refs[1], SHIFT / 25))
    assert refs[0, :, 0].min().item() == pytest.approx(8 / 25)


def test_cross_clip_keyframe_lands_a_gap_past_the_shifted_window(store: Path) -> None:
    config = KeyframeConditioningConfig(
        caption_shift_p=1.0, cross_clip_cond_p=1.0, cross_clip_cond_gap=(100, 100), frame0_cond_p=1.0
    )
    strategy = KeyframeConditioningStrategy(config)
    strategy.video_scale_factors = SCALE
    batch = _two_row_batch(store, (0, SHIFT), with_refs=False)
    batch["latents"]["sibling_cond_latent"] = torch.randn(2, C, 1, H, W)
    batch["latents"]["sibling_cond_valid"] = torch.tensor([True, True])
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    keyframe = inputs.video.positions[:, 0, F * HW : F * HW + HW]
    start = (keyframe[:, 0, 0] * 25).round().long()
    window_end = (F - 1) * 8
    assert start.tolist() == [window_end + 100, window_end + SHIFT + 100]
    assert torch.all(inputs.video_loss_mask[:, F * HW :] == 0)

    with pytest.raises(ValueError, match="cross_clip_cond_gap"):
        KeyframeConditioningConfig(caption_shift_p=0.5, cross_clip_cond_p=0.5)
    with pytest.raises(ValueError, match="min <= max"):
        KeyframeConditioningConfig(cross_clip_cond_gap=(200, 100))
    assert strategy.get_dataset_options()["caption_shift_p"] == 1.0


def test_outside_only_keyframe_is_never_a_frame_of_the_clip(store: Path) -> None:
    config = KeyframeConditioningConfig(
        cross_clip_cond_p=1.0, keyframe_outside_only=True, cross_clip_cond_gap=(100, 100)
    )
    strategy = KeyframeConditioningStrategy(config)
    strategy.video_scale_factors = SCALE
    batch = _two_row_batch(store, (0, 0), with_refs=False)
    sibling = torch.randn(2, C, 1, H, W)
    batch["latents"]["sibling_cond_latent"] = sibling
    batch["latents"]["sibling_cond_valid"] = torch.tensor([True, True])
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    keyframe = inputs.video.positions[:, 0, F * HW : F * HW + HW]
    assert ((keyframe[:, 0, 0] * 25).round().long() == (F - 1) * 8 + 100).all()
    assert torch.all(inputs.video.timesteps[:, :HW] == 0)

    # One row without a non-overlapping sibling: the whole batch appends nothing, frame 0 still held.
    batch["latents"]["sibling_cond_valid"] = torch.tensor([True, False])
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    assert inputs.video.latent.shape[1] == F * HW
    assert torch.all(inputs.video.timesteps[:, :HW] == 0)

    # The fixed eval never appends the clip's own candidate.
    fixed = FixedDraw(sigma=torch.full((2,), 0.5), noise=torch.randn(2, C, F, H, W))
    batch["latents"]["sibling_cond_valid"] = torch.tensor([True, True])
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler(), fixed=fixed)
    assert inputs.video.latent.shape[1] == F * HW

    with pytest.raises(ValueError, match="keyframe_outside_only"):
        KeyframeConditioningConfig(keyframe_outside_only=True)


def test_sibling_frame_comes_from_a_non_overlapping_window(tmp_path: Path) -> None:
    # Window 0's edge-cut sign runs to source frame 100 + 18 * 80 / 16 = 190, so the 185-265 sibling is out too.
    names = ["v_00000100_00000180", "v_00000150_00000230", "v_00000185_00000265", "v_00000400_00000480"]
    for i, name in enumerate(names):
        latents = {**_latents(i, ["cat"], [[8, 16]]), "bg_colour": "gray", "gloss_frame_spans_full": "[[8, 18]]"}
        for src, data in (("latents", latents), ("conditions", _conditions(i))):
            path = tmp_path / src / "v" / f"{name}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, path)
    dataset = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], sibling_cond_frames=True)
    idx = {Path(dataset.rel_path(i)).stem: i for i in range(len(dataset))}
    far = torch.load(tmp_path / "latents" / "v" / f"{names[3]}.pt", weights_only=True)["cond_latents"]
    for _ in range(20):
        sample = dataset[idx[names[0]]]["latents"]
        assert sample["sibling_cond_valid"]
        assert any(torch.equal(sample["sibling_cond_latent"], far[k]) for k in range(far.shape[0]))


def test_windows_of_another_segment_never_overlap(tmp_path: Path) -> None:
    # One YouTube video, two segments numbered from 0: seg2's 10-90 is another stretch of video than seg1's 0-80.
    names = ["v_seg1_track0_00000000_00000080", "v_seg1_track0_00000040_00000120", "v_seg2_track0_00000010_00000090"]
    for i, name in enumerate(names):
        latents = {**_latents(i, ["cat"], [[8, 16]]), "bg_colour": "gray"}
        for src, data in (("latents", latents), ("conditions", _conditions(i))):
            path = tmp_path / src / "v" / f"{name}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, path)
    (tmp_path / "ref_latents").mkdir()
    opts = InContextOptions(reference_spots="all", max_ref_frames=None, reference_p=0.0, sibling_buckets=True)
    dataset = PrecomputedDataset(str(tmp_path), ["latents", "conditions"], sibling_cond_frames=True, in_context=opts)
    idx = {Path(dataset.rel_path(i)).stem: i for i in range(len(dataset))}
    first = idx[names[0]]
    assert dataset.sibling_candidates(first, dataset._windows[first]) == [idx[names[2]]]  # not the overlapping seg1 one
    for _ in range(10):
        assert dataset[first]["latents"]["sibling_cond_valid"]
    sampler = InContextBatchSampler(dataset, 1, seed=0)
    assert all(sampler._has_sibling)  # seg1 0-80 and 40-120 each have the seg2 clip


def test_counterfactual_pairing_draws_only_from_each_spots_list(store: Path) -> None:
    # A repeated label is matched by its position in the window: the listed cat sits at 3/4 of the window.
    for src, data in (
        ("latents", _latents(6, ["cat", "dog", "cat"], [[1, 3], [6, 8], [12, 15]], targets=[True, False, False])),
        ("conditions", _conditions(6)),
    ):
        path = store / src / "vidD" / "vidD_00000000_00000040.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, path)
    picks = {
        "vidA/a1.pt": [
            {
                "label": "cat",
                "span": [2, 9],
                "refs": [{"key": "bsldict__cat__0"}, {"key": "bobsl__vidC__2"}, {"key": "not__in__store"}],
            }
        ],
        "vidB/b1.pt": [
            {"label": "cat", "span": [1, 4], "refs": [{"key": "bobsl__vidC__2"}]},
            {"label": "dog", "span": [6, 11], "refs": []},
        ],
        "vidD/vidD_00000000_00000040.pt": [{"label": "cat", "span": [30, 38], "refs": [{"key": "bobsl__vidC__2"}]}],
    }
    pairing = store / "counterfactual_refs.json"
    pairing.write_text(json.dumps({"clips": picks}))
    opts = InContextOptions(
        reference_spots="all", max_ref_frames=None, reference_p=1.0, pairing="counterfactual", pairing_file=str(pairing)
    )
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    pools = dataset.counterfactual_pools()
    assert [e.path for e in pools[idx["vidA/a1.pt"]][0]] == ["cat/bsldict__cat__0.pt", "cat/bobsl__vidC__2.pt"]
    assert [len(p) for p in pools[idx["vidD/vidD_00000000_00000040.pt"]]] == [0, 0, 1]
    assert pools[idx["vidA/a2.pt"]] == [()]  # not listed

    assert dataset.fixed_item(idx["vidA/a1.pt"]).refs == ("cat/bsldict__cat__0.pt",)  # best first
    assert dataset.fixed_item(idx["vidB/b1.pt"]) == idx["vidB/b1.pt"]  # dog's list is empty

    sampler = InContextBatchSampler(dataset, batch_size=1, seed=2)
    drawn = [b[0] for _ in range(20) for b in sampler]
    icl = [d for d in drawn if not isinstance(d, int)]
    assert {d.clip for d in icl} == {idx["vidA/a1.pt"]}  # every other clip has an empty or missing slot
    assert {d.refs for d in icl} == {("cat/bsldict__cat__0.pt",), ("cat/bobsl__vidC__2.pt",)}

    with pytest.raises(ValueError, match="pairing_file"):
        InContextConfig(pairing="counterfactual")


def _face_store(store: Path) -> tuple[Path, Path]:
    """One face reference for a1's cat (2 x 2 crop tokens, 3 latents, peak a quarter into its span)."""
    root = store / "faces"
    path = root / "face_latents" / "cat" / "face__k1.pt"
    path.parent.mkdir(parents=True)
    torch.save({"latents": torch.randn(C, 3, 2, 2), "peak_frac": 0.25}, path)
    spot = {"label": "cat", "span": [8, 20], "peak": 15, "speed": 1, "crop_box": [16.0, 8.0, 48.0, 40.0]}
    clips = {"vidA/a1.pt": [{**spot, "refs": [{"key": "face__k1"}, {"key": "face__missing"}]}]}
    pairing = store / "mouth_refs.json"
    pairing.write_text(json.dumps({"clips": clips}))
    return pairing, root


def test_face_references_are_drawn_timed_and_laid_over_the_face_box(store: Path) -> None:
    pairing, root = _face_store(store)
    opts = InContextOptions(
        reference_spots="all",
        max_ref_frames=None,
        reference_p=1.0,
        dict_p=1.0,
        faces=datasets.FaceOptions(pairing_file=str(pairing), root=str(root)),
    )
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    a1 = idx["vidA/a1.pt"]
    assert [s.picks for s in dataset.face_pools()[a1]] == [("cat/face__k1.pt",)]
    assert dataset.face_pools()[idx["vidA/a2.pt"]] == []
    assert dataset.fixed_item(a1).faces == ((0, "cat/face__k1.pt"),)

    sampler = InContextBatchSampler(dataset, batch_size=1, seed=0)
    drawn = [b[0] for _ in range(10) for b in sampler]
    assert all(d.faces == ((0, "cat/face__k1.pt"),) for d in drawn if not isinstance(d, int) and d.clip == a1)
    assert all(not d.faces for d in drawn if not isinstance(d, int) and d.clip != a1)

    item = ICLItem(a1, ("cat/bobsl__vidC__2.pt",), ((0, "cat/face__k1.pt"),))
    sample = dataset[item]["latents"]
    assert sample["icl_face_latents"].shape == (C, 2, 2, 2)  # latent 0 dropped
    times = sample["icl_face_times"]
    assert times[0, 0].item() == pytest.approx(8.0)
    assert times[-1, 1].item() == pytest.approx(21.0)
    assert torch.all(times[1:, 0] >= times[:-1, 0])
    assert torch.equal(sample["icl_face_box"], torch.tensor([16.0, 8.0, 48.0, 40.0]))

    for placement, dy in (("level2", 2 * H * 32), ("face", 0)):
        faces = FaceReferenceConfig(pairing_file=str(pairing), root=str(root), placement=placement)
        strategy = KeyframeConditioningStrategy(
            KeyframeConditioningConfig(in_context=InContextConfig(reference_p=1.0, faces=faces))
        )
        strategy.video_scale_factors = SCALE
        batch = default_collate([dataset[item], dataset[item]])
        fixed = FixedDraw(sigma=torch.tensor([0.3, 0.8]), noise=torch.randn(2, C, F, H, W))
        inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler(), fixed=fixed)
        n_face = 2 * 2 * 2
        pos = inputs.video.positions[0, :, -n_face:]
        assert inputs.video.latent.shape[1] == F * HW + HW + 3 * REF_H * REF_W + n_face
        assert torch.all(inputs.video_loss_mask[:, -n_face:] == 0)
        # The 64 px crop's 2 x 2 tokens tile the 32 px face box exactly.
        assert pos[2, :, 0].min().item() == pytest.approx(16.0)
        assert pos[2, :, 1].max().item() == pytest.approx(48.0)
        assert pos[1, :, 0].min().item() == pytest.approx(8.0 + dy)
        assert pos[1, :, 1].max().item() == pytest.approx(40.0 + dy)
        assert torch.allclose(pos[0], times.repeat_interleave(4, dim=0) / 25)


def test_warp_time_bounds_moves_the_peak_and_keeps_the_span() -> None:
    bounds = reference_time_bounds(5, (0, 31), 8, True)
    warped = warp_time_bounds(bounds, (0, 31), 0.5, 8.0)
    assert warped[0, 0].item() == pytest.approx(bounds[0, 0].item())
    assert warped[-1, 1].item() == pytest.approx(32.0)
    mid = warp_time_bounds(torch.tensor([[16.0, 16.0]]), (0, 31), 0.5, 8.0)
    assert mid[0, 0].item() == pytest.approx(8.0)


def test_caption_shift_moves_face_references_with_the_span(store: Path) -> None:
    pairing, root = _face_store(store)
    opts = InContextOptions(
        reference_spots="all",
        max_ref_frames=None,
        reference_p=1.0,
        dict_p=1.0,
        faces=datasets.FaceOptions(pairing_file=str(pairing), root=str(root)),
    )
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    a1 = {dataset.rel_path(i): i for i in range(len(dataset))}["vidA/a1.pt"]
    item = ICLItem(a1, ("cat/bobsl__vidC__2.pt",), ((0, "cat/face__k1.pt"),))
    rows = []
    for s in (0, SHIFT):
        sample = dataset[item]
        sample["latents"]["caption_shift"] = s
        rows.append(sample)
    faces = FaceReferenceConfig(pairing_file=str(pairing), root=str(root))
    strategy = KeyframeConditioningStrategy(
        KeyframeConditioningConfig(caption_shift_p=1.0, in_context=InContextConfig(reference_p=1.0, faces=faces))
    )
    strategy.video_scale_factors = SCALE
    inputs = strategy.prepare_training_inputs(default_collate(rows), UniformTimestepSampler())
    n_face, n_ref = 2 * 2 * 2, 3 * REF_H * REF_W
    pos = inputs.video.positions
    face, ref = pos[:, :, -n_face:], pos[:, :, -n_face - n_ref : -n_face]
    # Time follows the shifted span for the face block as for the gloss reference; space never moves.
    assert torch.allclose(face[1, 0] - face[0, 0], torch.full_like(face[1, 0], SHIFT / 25))
    assert torch.allclose(ref[1, 0] - ref[0, 0], torch.full_like(ref[1, 0], SHIFT / 25))
    assert torch.equal(face[1, 1:], face[0, 1:])
    assert torch.all(inputs.video_loss_mask[:, -n_face:] == 0)


def test_auxiliary_only_clips_train_named_only(store: Path) -> None:
    """dog is auxiliary in a2 (a reference exists, from vidB, but a2 holds no target, so it has no in-context
    caption) and in b1 (its only reference is b1's own video): neither draws."""
    for rel, aux in (("vidA/a2.pt", [True]), ("vidB/b1.pt", [False, True])):
        data = torch.load(store / "latents" / rel, weights_only=True)
        data["gloss_aux"] = json.dumps(aux)
        torch.save(data, store / "latents" / rel)
    opts = InContextOptions(reference_p=0.0, dict_p=1.0, reference_spots="extra")
    dataset = PrecomputedDataset(str(store), ["latents", "conditions"], in_context=opts)
    idx = {dataset.rel_path(i): i for i in range(len(dataset))}
    assert dataset.get_sample_meta()[idx["vidB/b1.pt"]].aux == (False, True)
    sampler = InContextBatchSampler(dataset, batch_size=1, seed=1)
    assert len(sampler) == len(dataset)
    drawn = [b[0] for _ in range(5) for b in sampler]
    assert drawn.count(idx["vidA/a2.pt"]) == 5  # plain caption, never dropped
    assert drawn.count(idx["vidB/b1.pt"]) == 5
    assert all(isinstance(d, int) for d in drawn)
