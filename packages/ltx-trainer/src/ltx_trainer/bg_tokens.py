"""Background-token drop for flat-background signer clips: leave the background out of the DiT forward.

Cutout clips have one flat background colour, so a token (one 32x32 px patch of one latent frame) is either on the
signer or on the background. Kept tokens travel with their RoPE positions, so the geometry the model sees is
unchanged; the sequence is simply shorter. No margin ring is grown around a mask here (one was measured not to help).

  training   ``KeyframeConditioningStrategy`` (``bg_drop:`` in the config). ``rule: prior`` keeps the tokens a
             face-registered reach prior covers (``reach_prior.npz``, placed by the clip's frame-0 face box from
             ``<preprocessed_data_root>/bg_faces``; no usable face keeps every token), never a token wholly in the
             cutout's padding, so sampling can compute the same set. ``rule: footprint`` keeps the clip's stored
             footprint
             (``scripts/bg_token_masks.py``: pixels that differ from the known background colour, matting glitches
             removed; a token is signer if it holds a signer pixel in any frame or keyframe candidate), loaded by
             the dataset (``bg_masks``) and applied as stored to every block of the sequence - all target frames,
             frame 0 included, and the appended keyframe - after the loss masks are built. One spatial footprint
             for the whole sample, so which tokens exist says nothing about which frames are conditioning. A
             sibling keyframe brings its own clip's footprint. A clip without a footprint file keeps every token.
             Each in-context reference keeps its own foreground by the sampling latent rule below, unioned over
             that reference's frames with no rings (``segment_keep``); face crops keep every token.
  sampling   ``TokenDropDenoiser`` (``eval.py --bg-drop``). A generated clip has no stored footprint, so the mask
             comes from the latents: a token's distance to the background latent (the median of the clean
             keyframe's border tokens) in units of the border tokens' own spread, foreground above ``tau``
             (``tau = 2`` reproduces the pixel rule with IoU 0.96, ``scripts/readout/bg_token_stats.py``). The
             target keeps the keyframe's silhouette dilated ``rings`` (the hands reach beyond the keyframe pose) in
             every frame, the clean blocks keep their exact masks (each reference its own, as in training, when
             the state's ``ref_frames`` lists them), and dropped target tokens get the background
             latent as their prediction so the final latent decodes to the flat colour. Without a clean keyframe
             nothing is dropped. ``rule: auto`` (default) uses that silhouette rule on a keyframe signfuse
             cut out (``keyframe_is_cutout``, by name and ``records.json``) and otherwise the prior, placed by the keyframe image's face box
             (``bg_faces.json`` beside the image), in every block.
"""

from __future__ import annotations

import functools
import json
import zlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

if TYPE_CHECKING:
    from ltx_core.types import LatentState


class BgDropConfig(BaseModel):
    """Training-time drop from the stored footprints under ``<preprocessed_data_root>/bg_masks``."""

    model_config = ConfigDict(extra="forbid")  # a stale field (`dilate`, `tau`, `source`) must fail, not be ignored

    min_keep_frac: float = Field(
        default=0.25, description="Never keep fewer than this share of the sequence", ge=0.0, le=1.0
    )
    rule: Literal["footprint", "prior"] = Field(
        default="footprint", description="footprint: the stored signer union; prior: the face-registered reach prior"
    )
    prior_k: int = Field(default=20, description="The prior keeps cells at least this many windows reached", ge=1)
    prior_mirror: bool = Field(default=False, description="Add the prior's left-right flip (left-handed signers)")
    prior_min_score: float = Field(
        default=0.5, description="A face below this detector score keeps every token", ge=0.0, le=1.0
    )
    min_foreground: float = Field(
        default=0.05,
        description="A footprint covering less than this share of the token grid is not a usable cutout mask (an "
        "empty or broken cutout): keep that sample's whole sequence and count it in the stats.",
        ge=0.0,
        le=1.0,
    )
    full_frame_p: float = Field(
        default=0.0,
        description="Share of optimisation steps that keep every token (no drop: the whole frame, background "
        "included, in the forward and the loss). Drawn once per optimisation step from the step number alone "
        "(full_frame_step), so every rank and micro-batch of the step agrees and a resume redraws the same steps.",
        ge=0.0,
        le=1.0,
    )
    keyframe: Literal["footprint", "own"] = Field(
        default="footprint",
        description="footprint: the keyframe block keeps the clip footprint (with a sibling keyframe, unioned with the "
        "sibling clip's), which spreads over the target's motion; own: the keyframe's own latent-rule silhouette, as "
        "sampling keeps it, and the target keeps its own footprint alone",
    )


def full_frame_step(step: int, p: float) -> bool:
    """Whether optimisation step *step* keeps every token: a uniform draw from crc32 of the step, so it needs no
    shared RNG state (ranks, micro-batches and resumed jobs agree) and about a share *p* of steps come out True."""
    if p <= 0.0:
        return False
    if p >= 1.0:
        return True
    return zlib.crc32(f"bg_full_frame:{step}".encode()) / 2**32 < p


@dataclass(frozen=True)
class SamplingDropConfig:
    """Sampling-time drop (``TokenDropDenoiser``): the latent rule on the clean keyframe."""

    tau: float = 2.0  # foreground threshold on the normalised latent distance
    seed_tau: float | None = 4.0  # hysteresis: a foreground component is kept only if one token scores above this
    rings: int = 3  # rings around the keyframe silhouette that define the target mask
    min_keep_frac: float = 0.25  # never keep fewer than this share of the sequence
    rule: Literal["auto", "silhouette", "prior"] = "auto"  # auto: silhouette on a signfuse cutout, else the prior
    prior_k: int = 20
    prior_mirror: bool = False
    prior_min_score: float = 0.5
    min_foreground: float = 0.05  # a reference with less foreground than this keeps every token, as in training


PRIOR_PATH = Path(__file__).with_name("reach_prior.npz")  # scripts/signer_reach/export_prior.py


class PriorRule(NamedTuple):
    k: int
    mirror: bool
    min_score: float


@functools.lru_cache(maxsize=8)
def reach_prior(k: int, mirror: bool) -> tuple[np.ndarray, float, float, float]:
    """Canvas mask in face units (cells at least *k* training windows reached, holes filled), ``u0, v0, delta``."""
    from scipy import ndimage  # noqa: PLC0415

    z = np.load(PRIOR_PATH)
    m = z["counts"] >= k
    if mirror:
        m |= m[:, ::-1]
    return ndimage.binary_fill_holes(m).astype(np.uint8), float(z["u0"]), float(z["v0"]), float(z["delta"])


def face_usable(face: dict | None, min_score: float) -> bool:
    """Whether a face entry has a box scoring at least *min_score*; without one every content token is kept."""
    return bool(face) and face.get("box") is not None and float(face.get("score") or 0.0) >= min_score


def prior_tokens(
    face: dict | None, k: int, mirror: bool, min_score: float, size: int = 512, token: int = 32
) -> np.ndarray:
    """``[size/token]^2`` bool: the tokens the prior covers from a face entry (``box`` x0 y0 x1 y1, ``score``,
    ``content`` top left h w), never one wholly in the padding; every content token without a usable face."""
    import cv2  # noqa: PLC0415

    g = size // token
    top, left, h, w = (face or {}).get("content") or (0, 0, size, size)
    px = np.zeros((size, size), bool)
    px[top : top + h, left : left + w] = True
    if not face_usable(face, min_score):
        return px.reshape(g, token, g, token).any(axis=(1, 3))
    mask, u0, v0, delta = reach_prior(k, mirror)
    x0, y0, x1, y1 = (float(v) for v in face["box"])
    a = ((x1 - x0) * (y1 - y0)) ** 0.5 * delta  # one canvas cell in px; the box centre is the origin
    m = np.array([[a, 0, (x0 + x1) / 2 + (u0 / delta + 0.5) * a - 0.5],
                  [0, a, (y0 + y1) / 2 + (v0 / delta + 0.5) * a - 0.5]])  # fmt: skip
    px &= cv2.warpAffine(mask, m, (size, size), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    return px.reshape(g, token, g, token).any(axis=(1, 3))


def load_faces(root: Path) -> dict[str, dict]:
    """``rel -> face entry`` from every ``<root>/bg_faces/*.json`` shard (``scripts/signer_reach/face_boxes.py``)."""
    faces: dict[str, dict] = {}
    for path in sorted((Path(root) / "bg_faces").glob("*.json")):
        faces.update(json.loads(path.read_text())["faces"])
    return faces


def image_face(png: Path) -> dict:
    """A keyframe image's face entry from ``bg_faces.json`` in its directory (``face_boxes.py --images``)."""
    path = Path(png).parent / "bg_faces.json"
    faces = json.loads(path.read_text())["faces"] if path.exists() else {}
    if Path(png).name not in faces:
        raise FileNotFoundError(f"{png}: no face entry in {path}; run scripts/signer_reach/face_boxes.py --images")
    return faces[Path(png).name]


def keyframe_is_cutout(png: Path) -> bool:
    """Whether a keyframe went through signfuse's cutout pipeline: named ``<stem>__<bg_colour>.png`` with a
    ``records.json`` beside it (keyed by file name or stem) giving that ``bg_colour``. Never read from the pixels."""
    png = Path(png)
    stem, sep, colour = png.stem.rpartition("__")
    path = png.parent / "records.json"
    if not sep or not path.exists():
        return False
    records = json.loads(path.read_text())
    rec = records.get(png.name) or records.get(stem) or {}
    return rec.get("bg_colour") == colour


def keyframe_keep(png: Path, cfg: SamplingDropConfig) -> Tensor | None:
    """``[H, W]`` bool kept tokens for a generation conditioned on the keyframe image *png*: every content token
    without a usable face, None for the silhouette rule (a signfuse cutout under ``auto``), else the prior."""
    face = image_face(png)
    if not face_usable(face, cfg.prior_min_score):
        return torch.from_numpy(prior_tokens(face, cfg.prior_k, cfg.prior_mirror, cfg.prior_min_score))
    if cfg.rule == "silhouette" or (cfg.rule == "auto" and keyframe_is_cutout(png)):
        return None
    return torch.from_numpy(prior_tokens(face, cfg.prior_k, cfg.prior_mirror, cfg.prior_min_score))


def sampling_config(metadata: dict, **overrides: object) -> SamplingDropConfig:
    """The sampling rule for a checkpoint: ``auto``, with the prior settings its ``bg_drop`` metadata trained."""
    trained = json.loads(metadata["bg_drop"]) if metadata.get("bg_drop") else {}
    keys = ("prior_k", "prior_mirror", "prior_min_score", "min_foreground")
    prior = {k: trained[k] for k in keys if k in trained}
    return replace(SamplingDropConfig(**prior), **overrides)


def install_token_drop() -> dict:
    """Route the distilled pipeline's denoiser through ``TokenDropDenoiser``; set the returned state's ``cfg``,
    ``grid``, (prior rule) ``keep`` and (in-context) ``ref_frames`` before each pipeline call."""
    from ltx_pipelines import distilled  # noqa: PLC0415

    state: dict = {"cfg": SamplingDropConfig(), "grid": None, "keep": None, "ref_frames": None}
    distilled.SimpleDenoiser = lambda v, a: TokenDropDenoiser(
        v, a, state["cfg"], state["grid"], state["keep"], state["ref_frames"]
    )
    return state


Grid = tuple[int, int, int]  # (frames, height, width) of one token block, frame-major


def block_scores(tokens: Tensor, grid: Grid) -> Tensor:
    """``[B, N, C]`` clean tokens of one block laid out on *grid* -> ``[B, N]`` distance to the block's background.

    Background = per-sample median over the border tokens of every frame; the distance is divided by the median
    distance of those border tokens so the score is in units of the background's own spread (1 ~ background).
    """
    b, n, c = tokens.shape
    f, h, w = grid
    assert n == f * h * w, (n, grid)
    x = tokens.float().reshape(b, f, h, w, c)
    ring = torch.zeros(h, w, dtype=torch.bool, device=tokens.device)
    ring[0], ring[-1], ring[:, 0], ring[:, -1] = True, True, True, True
    border = x[:, :, ring]  # [B, F, Nb, C]
    bg = border.flatten(1, 2).median(dim=1).values  # [B, C]
    d = (x - bg.view(b, 1, 1, 1, c)).norm(dim=-1)  # [B, F, H, W]
    scale = (border - bg.view(b, 1, 1, c)).norm(dim=-1).flatten(1).median(dim=1).values.clamp_min(1e-6)  # [B]
    return (d / scale.view(b, 1, 1, 1)).reshape(b, n)


def background_vector(tokens: Tensor, grid: Grid) -> Tensor:
    """``[B, C]`` the block's background latent (median of its border tokens), for filling dropped tokens."""
    b, n, c = tokens.shape
    f, h, w = grid
    x = tokens.float().reshape(b, f, h, w, c)
    ring = torch.zeros(h, w, dtype=torch.bool, device=tokens.device)
    ring[0], ring[-1], ring[:, 0], ring[:, -1] = True, True, True, True
    return x[:, :, ring].flatten(1, 2).median(dim=1).values.to(tokens.dtype)


def dilate(mask: Tensor, grid: Grid, rings: int) -> Tensor:
    """``[B, N]`` bool on *grid* -> the mask grown by *rings* 8-neighbourhoods within each frame."""
    if rings <= 0:
        return mask
    b = mask.shape[0]
    f, h, w = grid
    x = mask.float().reshape(b * f, 1, h, w)
    for _ in range(rings):
        x = F.max_pool2d(x, 3, stride=1, padding=1)
    return (x > 0).reshape(b, f * h * w)


def hysteresis(keep: Tensor, seeds: Tensor, grid: Grid) -> Tensor:
    """Components of ``keep`` (8-connected within a frame) that contain a seed: a flood fill by max-pooling."""
    b = keep.shape[0]
    f, h, w = grid
    k = keep.float().reshape(b * f, 1, h, w)
    reach = (seeds & keep).float().reshape(b * f, 1, h, w)
    for _ in range(h + w):  # the longest 8-connected path across the grid
        grown = F.max_pool2d(reach, 3, stride=1, padding=1) * k
        if bool((grown == reach).all()):
            break
        reach = grown
    return (reach > 0).reshape(b, f * h * w)


def foreground_mask(scores: Tensor, grid: Grid, cfg: SamplingDropConfig, rings: int = 0, union: bool = False) -> Tensor:
    """``[B, N]`` bool: the block's foreground by the latent rule, per token or (``union``) the same footprint -
    the union over the block's frames - in every frame, grown by *rings*."""
    b = scores.shape[0]
    f, h, w = grid
    keep = scores > cfg.tau
    if cfg.seed_tau is not None:
        keep = hysteresis(keep, scores > cfg.seed_tau, grid)
    if union:
        keep = keep.reshape(b, f, h * w).any(dim=1, keepdim=True).expand(b, f, h * w).reshape(b, -1)
    return dilate(keep, grid, rings)


def segment_keep(
    tokens: Tensor, segments: Tensor, hw: tuple[int, int], cfg: SamplingDropConfig, min_foreground: float
) -> tuple[Tensor, Tensor]:
    """Clean reference block ``[B, F*H*W, C]`` + ``segments [B, F]`` (which reference each latent frame belongs to)
    -> ``[B, F*H*W]`` keep mask and scores: each reference's latent-rule foreground, unioned over its own frames
    with no rings; a reference whose union covers less than *min_foreground* of the grid keeps every token."""
    b, n, c = tokens.shape
    h, w = hw
    f = n // (h * w)
    assert segments.shape == (b, f), (segments.shape, (b, f))
    x = tokens.reshape(b, f, h * w, c)
    keep = torch.ones(b, f, h * w, dtype=torch.bool, device=tokens.device)
    scores = torch.zeros(b, f, h * w, device=tokens.device)
    for i in range(b):
        for s in segments[i].unique().tolist():
            sel = segments[i] == s
            g = (int(sel.sum()), h, w)
            sc = block_scores(x[i, sel].reshape(1, -1, c), g)
            fg = foreground_mask(sc, g, cfg, union=True)
            if fg.float().mean().item() >= min_foreground:
                keep[i, sel] = fg.view(g[0], h * w)
            scores[i, sel] = sc.view(g[0], h * w)
    return keep.reshape(b, n), scores.reshape(b, n)


def ring_distance(mask: Tensor) -> Tensor:
    """``[B, H, W]`` bool -> ``[B, H, W]`` how many 8-neighbourhood rings each token is from the mask (0 inside)."""
    b, h, w = mask.shape
    x = mask.float().view(b, 1, h, w)
    dist = torch.where(mask, 0, h + w).to(torch.int64)
    for r in range(1, h + w):
        x = F.max_pool2d(x, 3, stride=1, padding=1)
        grown = x.view(b, h, w) > 0
        dist = torch.where(grown & (dist > r), r, dist)
        if bool(grown.all()):
            break
    return dist


def select_tokens(keep: Tensor, scores: Tensor, min_keep_frac: float) -> Tensor:
    """``[B, N]`` keep mask + scores -> sorted ``[B, K]`` indices, the same K for the whole batch.

    K is the batch maximum of the kept count, never below ``min_keep_frac * N``; samples with fewer kept tokens are
    topped up with their highest-scoring other tokens.
    """
    n = keep.shape[1]
    k = min(n, max(int(keep.sum(1).max().item()), int(round(min_keep_frac * n)), 1))
    # kept first (score + large offset), then the remaining tokens by score
    ranked = scores + keep.float() * (scores.abs().max() + 1e3)
    return ranked.topk(k, dim=1).indices.sort(dim=1).values


def gather_tokens(x: Tensor, idx: Tensor, dim: int = 1) -> Tensor:
    """Gather the token axis *dim* of ``x`` with per-sample indices ``idx [B, K]`` (other axes untouched)."""
    shape = [1] * x.ndim
    shape[0], shape[dim] = idx.shape
    index = idx.view(shape).expand(*[x.shape[i] if i != dim else idx.shape[1] for i in range(x.ndim)])
    return x.gather(dim, index)


@dataclass
class TokenBlocks:
    """Where each block of a token sequence starts, how it is laid out and what it is:
    ``[(start, (F, H, W), role), ...]`` with role in ``target`` (first), ``keyframe``, ``reference``, ``face``."""

    blocks: list[tuple[int, Grid, str]]

    def keep_indices(
        self, foot: Tensor, cfg: BgDropConfig, seq_len: int, own: dict[int, Tensor] | None = None
    ) -> tuple[Tensor, dict]:
        """Kept tokens ``[B, H, W]`` bool (footprint or prior) -> ``[B, K]`` indices into the ``seq_len`` tokens: the
        same spatial positions in every block, except blocks in *own* (start -> ``[B, n]`` keep mask, the
        references' own masks) and ``face`` blocks, which keep every token."""
        b, h, w = foot.shape
        own = own or {}
        n = sum(g[0] * g[1] * g[2] for _, g, _ in self.blocks)
        assert n == seq_len, f"blocks cover {n} tokens, the sequence has {seq_len}"
        not_cutout = foot.flatten(1).float().mean(1) < cfg.min_foreground  # too little foreground: keep everything
        foot = foot.reshape(b, -1)  # [B, H*W]
        keep = torch.zeros(b, n, dtype=torch.bool, device=foot.device)
        shared = []  # blocks that take the clip's spatial set
        for start, grid, role in self.blocks:
            size = grid[0] * grid[1] * grid[2]
            if start in own:
                keep[:, start : start + size] = own[start]
            elif role == "face":
                keep[:, start : start + size] = True
            else:
                assert role != "reference", f"reference block at {start} has no mask of its own"
                assert grid[1:] == (h, w), (grid, (h, w))
                keep[:, start : start + size] = foot.unsqueeze(1).expand(b, grid[0], h * w).reshape(b, -1)
                shared.append((start, grid))
        for start, grid in shared:  # a clip without a usable footprint keeps its own blocks whole
            keep[not_cutout, start : start + grid[0] * h * w] = True
        scores = torch.full((b, n), -float(h + w + 1), device=foot.device)  # own-mask blocks are topped up last
        ring = (
            -ring_distance(foot.view(b, h, w)).reshape(b, -1).float()
            if cfg.rule == "prior"  # top rows up with the nearest rings around the prior, like a wider prior would
            else torch.zeros(b, h * w, device=foot.device)
        )
        for start, grid in shared:
            scores[:, start : start + grid[0] * h * w] = ring.unsqueeze(1).expand(b, grid[0], h * w).reshape(b, -1)
        # rows below the batch maximum are topped up with the highest-scoring background tokens
        idx = select_tokens(keep, scores, cfg.min_keep_frac)
        stats = {
            "tokens": n,
            "kept": idx.shape[1],
            "foreground": keep.float().mean().item(),
            "not_cutout": int(not_cutout.sum()),
        }
        return idx, stats


class TokenDropDenoiser:
    """``SimpleDenoiser`` twin that forwards only the kept tokens (see the module docstring)."""

    last_stats: dict = {}

    def __init__(
        self,
        v_context: Tensor | None,
        a_context: Tensor | None,
        cfg: SamplingDropConfig,
        target_grid: Grid,
        keep: Tensor | None = None,
        ref_frames: list[int] | None = None,
    ):
        self.v_context, self.a_context = v_context, a_context
        self.cfg, self.target_grid = cfg, target_grid
        self.keep = keep  # [H, W] bool: the prior rule's tokens, kept in the target and keyframe as in training
        self.ref_frames = ref_frames  # latent frames of each appended reference, in order (None: one block)
        self.keep_idx: Tensor | None = None
        self.fill: Tensor | None = None
        self.stats: dict = {}
        TokenDropDenoiser.last_stats = self.stats  # readable after the pipeline call (eval.py timing json)

    def _plan(self, state: LatentState) -> None:
        """Decide once per generation which tokens to forward, from the clean conditioning tokens of the state."""
        b, n, c = state.latent.shape
        f, h, w = self.target_grid
        n0, hw = f * h * w, h * w
        clean_tok = state.denoise_mask[..., 0] <= 0  # [B, N] tokens held clean (keyframe, references, frame-0 hold)
        keep = torch.ones(b, n, dtype=torch.bool, device=state.latent.device)
        scores = torch.zeros(b, n, device=state.latent.device)
        source = None  # the keyframe block whose silhouette defines the target mask
        if n > n0 and bool(clean_tok[:, n0 : n0 + hw].all()):
            source = (n0, (1, h, w))
        elif bool(clean_tok[:, :hw].all()):
            source = (0, (1, h, w))
        if self.keep is not None:  # the prior rule: one spatial set in the target and keyframe, as in training
            assert n % hw == 0, (n, hw)
            keep = self.keep.to(state.latent.device).reshape(1, 1, hw).expand(b, n // hw, hw).reshape(b, n)
            if source is not None:
                s0, g0 = source
                self.fill = background_vector(state.latent[:, s0 : s0 + hw], g0).view(b, 1, c)
            pos = n0 + (hw if source is not None and source[0] == n0 else 0)
            self._reference_tail(state, pos, keep, scores, clean_tok)
            self.keep_idx = select_tokens(keep, scores, self.cfg.min_keep_frac)
            self.stats.update({"tokens": n, "kept": int(self.keep_idx.shape[1]), "target_tokens": n0, "rule": "prior"})
            return
        if source is not None:
            s0, g0 = source
            ks = block_scores(state.latent[:, s0 : s0 + hw], g0)
            sil = foreground_mask(ks, g0, self.cfg, self.cfg.rings)  # [B, hw]
            keep[:, :n0] = sil.view(b, 1, hw).expand(b, f, hw).reshape(b, n0)
            scores[:, :n0] = ks.view(b, 1, hw).expand(b, f, hw).reshape(b, n0)
            self.fill = background_vector(state.latent[:, s0 : s0 + hw], g0).view(b, 1, c)
            if s0 == 0:  # frame 0 held clean in place: keep its own exact mask
                keep[:, :hw] = foreground_mask(ks, g0, self.cfg)
        self.stats["target_mask_source"] = None if source is None else ("keyframe_block" if source[0] else "frame0")
        # appended clean blocks: the keyframe (hw tokens) and references (multiples of hw), each with its own exact mask
        pos = n0
        if source is not None and source[0] == n0:
            keep[:, n0 : n0 + hw] = foreground_mask(ks, g0, self.cfg)
            scores[:, n0 : n0 + hw] = ks
            pos = n0 + hw
        self._reference_tail(state, pos, keep, scores, clean_tok)
        self.keep_idx = select_tokens(keep, scores, self.cfg.min_keep_frac)
        self.stats.update({"tokens": n, "kept": int(self.keep_idx.shape[1]), "target_tokens": n0, "rule": "silhouette"})

    def _reference_tail(self, state: LatentState, pos: int, keep: Tensor, scores: Tensor, clean_tok: Tensor) -> None:
        """The clean tokens after *pos* (references): each reference's own union foreground (``segment_keep``)."""
        b, n, _ = state.latent.shape
        _, h, w = self.target_grid
        hw = h * w
        if n <= pos or (n - pos) % hw or not bool(clean_tok[:, pos:].all()):
            return
        frames = self.ref_frames or [(n - pos) // hw]
        assert sum(frames) * hw == n - pos, (frames, n - pos)
        seg = torch.repeat_interleave(torch.arange(len(frames)), torch.tensor(frames)).to(state.latent.device)
        rk, rs = segment_keep(state.latent[:, pos:], seg.expand(b, -1), (h, w), self.cfg, self.cfg.min_foreground)
        keep[:, pos:] = rk
        scores[:, pos:] = rs

    def __call__(self, transformer, video_state, audio_state, sigmas: Tensor, step_index: int):  # noqa: ANN001
        from ltx_pipelines.utils.denoisers import DenoisedLatentResult  # noqa: PLC0415
        from ltx_pipelines.utils.helpers import modality_from_latent_state  # noqa: PLC0415

        sigma = sigmas[step_index]
        if video_state is None:
            raise ValueError("TokenDropDenoiser needs a video state")
        if self.keep_idx is None:
            self._plan(video_state)
        full = modality_from_latent_state(video_state, self.v_context, sigma.expand(video_state.latent.shape[0]))
        idx = self.keep_idx
        kw = {
            "latent": gather_tokens(full.latent, idx),
            "timesteps": gather_tokens(full.timesteps, idx),
            "positions": gather_tokens(full.positions, idx, dim=2),
        }
        if full.keyframes_mask is not None:
            kw["keyframes_mask"] = gather_tokens(full.keyframes_mask, idx)
        if full.attention_mask is not None:
            kw["attention_mask"] = gather_tokens(gather_tokens(full.attention_mask, idx, dim=1), idx, dim=2)
        pos_video = replace(full, **kw)
        pos_audio = (
            modality_from_latent_state(audio_state, self.a_context, sigma.expand(audio_state.latent.shape[0]))
            if audio_state is not None
            else None
        )
        denoised_kept, denoised_audio = transformer(video=pos_video, audio=pos_audio, perturbations=None)
        # dropped tokens: the background latent as their x0 (clean conditioning tokens are re-blended by the loop anyway)
        base = (
            video_state.latent
            if self.fill is None
            else self.fill.to(video_state.latent.dtype).expand_as(video_state.latent)
        )
        denoised = base.clone().to(denoised_kept.dtype)
        denoised.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, denoised.shape[-1]), denoised_kept)
        return (
            DenoisedLatentResult.result_or_none(denoised=denoised),
            DenoisedLatentResult.result_or_none(denoised=denoised_audio),
        )
