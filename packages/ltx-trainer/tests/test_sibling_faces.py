"""Cross-clip siblings: a leaf with stamped signer faces only pairs clips of one signer."""

from pathlib import Path

import torch

from ltx_trainer.datasets import PrecomputedDataset

C, F, H, W, K, L, D = 4, 3, 4, 4, 2, 5, 8


def _face(i: int) -> torch.Tensor:
    e = torch.zeros(512, dtype=torch.float16)
    e[i] = 1
    return e


def _leaf(root: Path, faces: dict[str, torch.Tensor | None]) -> PrecomputedDataset:
    for i, (name, face) in enumerate(faces.items()):
        g = torch.Generator().manual_seed(i)
        latents = {"latents": torch.randn(C, F, H, W, generator=g), "num_frames": F, "height": H, "width": W,
                   "fps": 25.0, "cond_frame_idxs": [3, 7], "cond_latents": torch.randn(K, C, 1, H, W, generator=g),
                   "dataset": "youtube_asl", "bg_colour": "gray"}  # fmt: skip
        if face is not None:
            latents["face_mean"] = face
        conditions = {"video_prompt_embeds": torch.randn(L, D, generator=g),
                      "prompt_attention_mask": torch.ones(L, dtype=torch.bool)}  # fmt: skip
        for src, data in (("latents", latents), ("conditions", conditions)):
            path = root / src / "vid" / f"{name}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, path)
    return PrecomputedDataset(str(root), ["latents", "conditions"], sibling_cond_frames=True)


def _groups(dataset: PrecomputedDataset, draws: int = 30) -> dict[str, set[str]]:
    """Per clip, the clips its cross-clip keyframe was drawn from over ``draws`` samples."""
    stems = [Path(dataset.rel_path(i)).stem for i in range(len(dataset))]
    cands = [dataset[i]["latents"]["cond_latents"] for i in range(len(dataset))]
    out = {}
    for i, stem in enumerate(stems):
        seen = set()
        for _ in range(draws):
            lat = dataset[i]["latents"]
            if lat["sibling_cond_valid"]:
                seen |= {stems[j] for j in range(len(stems)) if j != i
                         and any(torch.equal(lat["sibling_cond_latent"], c) for c in cands[j])}  # fmt: skip
        out[stem] = seen
    return out


def test_siblings_share_the_signer(tmp_path: Path) -> None:
    # two signers in one video (two tracks), plus a window whose signer showed no face
    faces = {"a_00000000_00000080": _face(0), "a_00000200_00000280": _face(0),
             "b_00000000_00000080": _face(1), "b_00000400_00000480": _face(1), "n_00000600_00000680": None}  # fmt: skip
    groups = _groups(_leaf(tmp_path, faces))
    assert groups["a_00000000_00000080"] == {"a_00000200_00000280"}
    assert groups["b_00000000_00000080"] == {"b_00000400_00000480"}
    assert groups["n_00000600_00000680"] == set()
    groups = _groups(PrecomputedDataset(str(tmp_path), ["latents", "conditions"], sibling_cond_frames=True))
    assert groups["a_00000000_00000080"] == {"a_00000200_00000280"}  # the same from the cache


def test_a_leaf_without_faces_keeps_the_background_rule(tmp_path: Path) -> None:
    names = ["x_00000000_00000080", "y_00000200_00000280", "z_00000400_00000480"]
    groups = _groups(_leaf(tmp_path, dict.fromkeys(names)))
    assert all(len(g) == 2 for g in groups.values())
