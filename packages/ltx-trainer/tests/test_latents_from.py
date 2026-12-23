"""Head clips (``encode_signfuse.py --latents-from``) and captions whose shift was drawn at encode time."""

from pathlib import Path

import torch

from ltx_trainer.datasets import PrecomputedDataset

C, F_PARENT, F_HEAD, H, W, K, L, D = 4, 21, 11, 4, 4, 2, 5, 8


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)


def test_head_clip_slices_its_parent(tmp_path: Path) -> None:
    parent = torch.randn(C, F_PARENT, H, W)
    _save(tmp_path / "parent_leaf" / "latents" / "vid" / "vid_00000000_00000080.pt", {"latents": parent})
    head = {"latents_from": "parent_leaf/latents/vid/vid_00000000_00000080.pt", "num_frames": F_HEAD, "height": H,
            "width": W, "fps": 25.0, "cond_frame_idxs": [3, 7], "cond_latents": torch.randn(K, C, 1, H, W),
            "dataset": "bobsl", "bg_colour": "gray"}  # fmt: skip
    leaf = tmp_path / "head_leaf"
    _save(leaf / "latents" / "vid" / "vid_00000000_00000040.pt", head)
    conditions = {"video_prompt_embeds": torch.randn(L, D), "prompt_attention_mask": torch.ones(L, dtype=torch.bool)}
    _save(leaf / "conditions" / "vid" / "vid_00000000_00000040.pt", conditions)
    item = PrecomputedDataset(str(leaf), ["latents", "conditions"])[0]
    assert torch.equal(item["latents"]["latents"], parent[:, :F_HEAD])
    assert item["latents"]["num_frames"] == F_HEAD
    assert "latents_from" not in item["latents"]  # collates with full clips of the same dataset


def _baked_leaf(root: Path, frames: int) -> Path:
    latents = {"latents": torch.randn(C, F_HEAD, H, W), "num_frames": F_HEAD, "height": H, "width": W, "fps": 25.0,
               "cond_frame_idxs": [3, 7], "cond_latents": torch.randn(K, C, 1, H, W), "dataset": "bobsl",
               "bg_colour": "gray"}  # fmt: skip
    conditions = {"video_prompt_embeds": torch.randn(L, D), "prompt_attention_mask": torch.ones(L, dtype=torch.bool),
                  "caption_shift_frames": frames}  # fmt: skip
    _save(root / "latents" / "vid" / "vid_00000000_00000040.pt", latents)
    _save(root / "conditions" / "vid" / "vid_00000000_00000040.pt", conditions)
    return root


def test_baked_caption_shift_is_served_and_guards_unshifted_passes(tmp_path: Path) -> None:
    import pytest  # noqa: PLC0415

    leaf = _baked_leaf(tmp_path / "shifted", 312)
    item = PrecomputedDataset(str(leaf), ["latents", "conditions"], caption_shift_p=0.75)[0]
    assert item["latents"]["caption_shift"] == 312
    assert "caption_shift_frames" not in item["conditions"]
    with pytest.raises(ValueError, match="shifted at encode time"):
        PrecomputedDataset(str(leaf), ["latents", "conditions"])[0]
    plain = _baked_leaf(tmp_path / "plain", 0)
    assert "caption_shift" not in PrecomputedDataset(str(plain), ["latents", "conditions"])[0]["latents"]
