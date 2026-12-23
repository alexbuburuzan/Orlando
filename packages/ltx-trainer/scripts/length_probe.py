"""Length-extrapolation probe: why do gloss sequences break past 81 frames when shifted windows do not?

Arms are ``L<frames>`` plus ``_``-joined flags: ``band`` limits video self-attention to +-``--band`` pixel frames
(single-frame anchor tokens stay visible to all), ``win`` limits each token to one training-sized window (frame 0 plus
``--win`` generated latents centred on it, clamped at the ends; the keyframe stays visible), ``winnear`` also hides
frame 0 from windows that do not start at latent 1, ``logn`` scales logits by log(keys) / log(``--logn-ref``),
``anchor`` adds log(visible keys / ``--logn-ref``) to the anchor tokens' logits, ``cap81`` keeps the 81-frame arm's
glosses and spans, ``kf250`` / ``kf0`` / ``kfnone`` override ``--cond``, ``loccap`` gives each latent frame a caption of
only the glosses within +-``--cap-reach`` frames (captions encoded separately, text cross-attention masked per token).
``--cap-window`` with ``win`` captions the signs >= 75% inside each token's window instead.
``--custom`` renders one given sequence (JSON: glosses, spans, cond_image, seed, prompt_seed, mouth;
optional captions / mouthings word lists; a null mouthing leaves that sign unmouthed) across the arms.
Spec fields (any may also come from the CLI): ``language`` (bsl / asl, every caption incl. window captions), ``shift``
(caption frame numbers and RoPE time of latents 1.. move by T, latent 0 stays at 0, as training's caption shift),
``cond`` (frame0 / end / auto / none; ``end`` = the image only past the video, at last frame + shift + ``--end-gap``),
``also_end`` (frame0 plus that appended image, the default f0s8k188), ``kf_per_window`` (that image once per window, at the
window's last frame + shift + gap, visible to that window only), ``refs`` (one in-context clip per gloss or null,
paths under ``--ref-root``; those signs get the placeholder clause). A spec file holds any number of videos: the model
loads once per process (``--shard i/n`` splits a list over processes; finished videos are skipped).
``render`` writes a signmatch_eval.py-readable step dir plus per-clip frame-to-frame attention stats; ``summarize``
prints both. ``--lora-strength 0`` runs the base model through the same plan.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as qe
import eval_protocol as ep
import sequence_gen as sg

from ltx_trainer import logger

FLAGS = {"band", "win", "winnear", "logn", "anchor", "cap81", "kf250", "kf0", "kfnone", "loccap"}
ATTN_FLAGS = ("band", "win", "winnear", "logn", "anchor")
DEFAULT_ARMS = ["L81", "L161", "L161_band", "L161_logn"]


def parse_arm(arm: str) -> tuple[int, set[str]]:
    m = re.match(r"^L(\d+)((?:_[a-z0-9]+)*)$", arm)
    flags = set(m[2].split("_")[1:]) if m else set()
    if not m or int(m[1]) % 8 != 1 or flags - FLAGS:
        raise SystemExit(f"bad arm {arm!r}: want L<8k+1> plus _-joined flags from {sorted(FLAGS)}")
    return int(m[1]), flags


def latent_mid(latent: int) -> float:
    return 0.5 if latent == 0 else 8 * latent - 3


def window_range(lat: int, n_lat: int, win: int) -> tuple[int, int]:
    """Pixel frames of the attention window of latent ``lat`` under ``win`` (frame 0 takes the first window)."""
    start = min(max(lat - win // 2, 1), max(1, n_lat - win))
    return 8 * start - 7, 8 * (start + win - 1)


def local_captions(
    spots: list[dict],
    mouthings: list[dict] | None,
    nf: int,
    reach: float,
    seed: int,
    win: int | None = None,
    min_inside: float = 0.75,
    sorted_p: float = 0.0,
    language: str = "bsl",
    shift: int = 0,
) -> dict:
    """One caption per run of latents with the same spots: those within +-reach of the latent centre, or with ``win``
    those with >= ``min_inside`` of their frames inside the latent's attention window (the training edge rule)."""
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    groups, latent_group = [], []
    n_lat = (nf - 1) // 8 + 1
    for lat in range(n_lat):
        if win is None:
            mid = latent_mid(lat)
            ids = [i for i, sp in enumerate(spots) if sp["end"] >= mid - reach and sp["start"] <= mid + reach]
        else:
            w0, w1 = window_range(lat, n_lat, win)
            inside = [min(sp["end"], w1) - max(sp["start"], w0) + 1 for sp in spots]
            ids = [i for i, sp in enumerate(spots) if inside[i] >= min_inside * (sp["end"] - sp["start"] + 1)]
            if not ids:  # long signs only partly inside: caption the one this window overlaps most
                ids = [max(range(len(spots)), key=lambda i: inside[i])]
        if not groups or groups[-1]["ids"] != ids:
            groups.append({"ids": ids, "latents": [lat, lat]})
        groups[-1]["latents"][1] = lat
        latent_group.append(len(groups) - 1)
    for g in groups:
        sub = [spots[i] for i in g["ids"]]
        mouths = None if mouthings is None else [m for m in mouthings if m["spot"] in g["ids"]]
        g["prompt"] = (
            build_spots_prompt(
                sub, seed=seed, mouthings=mouths, sorted_p=sorted_p, language=language, shift=shift, reference=ref_mode(sub)
            )
            if sub
            else None
        )
    if any(g["prompt"] is None for g in groups):
        raise SystemExit("a latent frame has no gloss in its caption scope; raise --cap-reach or pack signs closer")
    return {"groups": groups, "latent_group": latent_group}


def ref_mode(spots: list[dict]) -> str | None:
    """Caption mode of a window as in training: plain, placeholder (every sign in-context) or extra_placeholder (some)."""
    n = sum(1 for sp in spots if sp.get("ref"))
    return None if n == 0 else "placeholder" if n == len(spots) else "extra_placeholder"


def window_starts(nf: int, win: int) -> list[int]:
    """First latent of every distinct attention window of an ``nf``-frame video (as AttnProbe's win mode)."""
    n_lat = (nf - 1) // 8 + 1
    return sorted({min(max(lat - win // 2, 1), max(1, n_lat - win)) for lat in range(1, max(n_lat, 2))})


def window_keyframes(nf: int, shift: int, gap: int, win: int) -> list[tuple[int, int]]:
    """(image frame, window start) per window: each window's own copy of the end image, at the window's last frame
    + shift + gap (training: 80 + 8 + 100 = 188 for an 81-frame clip). Videos of one window keep last frame + 8 + 100."""
    return [(min(8 * (s + win - 1), nf - 1) + shift + gap, s) for s in window_starts(nf, win)]


def image_frames(cond: str, also_end: bool, nf: int, shift: int, gap: int, kf_win: int | None = None) -> list[int]:
    """Frame indices the reference image is given at: frame 0 and / or past the end (last frame + shift + gap).
    ``kf_win``: one end image per attention window instead (see window_keyframes)."""
    ends = [f for f, _ in window_keyframes(nf, shift, gap, kf_win)] if kf_win else [nf - 1 + shift + gap]
    frames = {"frame0": [0], "end": list(ends), "auto": [nf + 169], "none": []}[cond]
    return frames + [e for e in ends if e not in frames] if also_end else frames


def custom_plan(args: argparse.Namespace, vocab: dict) -> list[dict]:
    specs = json.loads(args.custom.read_text())
    return [c for spec in (specs if isinstance(specs, list) else [specs]) for c in custom_clips(args, vocab, spec)]


def custom_clips(args: argparse.Namespace, vocab: dict, spec: dict) -> list[dict]:
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    if "spans" not in spec:
        nf = parse_arm(spec["arms"][0])[0]
        spec["spans"], _, spec["scale"] = sg.layout(
            [vocab[g]["span_len"] for g in spec["glosses"]], ep.PACK_GAP, ep.PACK_START, 3, nf
        )
    words = spec.get("captions") or [vocab[g].get("caption") or g if g in vocab else g for g in spec["glosses"]]
    refs = spec.get("refs") or [None] * len(spec["glosses"])
    spots = [
        {"gloss": g, "start": s0, "end": s1, **({"caption": w} if w != g else {}), **({"ref": r, "target": False} if r else {})}
        for g, w, r, (s0, s1) in zip(spec["glosses"], words, refs, spec["spans"], strict=True)
    ]
    lang, shift = spec.get("language", args.language), int(spec.get("shift", args.shift))
    cond_mode, also_end = spec.get("cond", args.cond), bool(spec.get("also_end", args.also_end))
    mouth_words = spec.get("mouthings") or [None if r else w for w, r in zip(words, refs, strict=True)]
    mouthings = (
        [
            {
                "word": w,
                "frame": (f := s0 + round(ep.MOUTH_PEAK_REL * (s1 - s0))),
                "start": f,
                "spot": i,
                **({"span": [s0, s1]} if spec.get("mouth") == "span" else {}),
            }
            for i, (w, (s0, s1)) in enumerate(zip(mouth_words, spec["spans"], strict=True))
            if w  # a null mouthing: no [SPEECH] clause for that sign (none left -> the default speech line, as in training)
        ]
        if spec.get("mouth")
        else []
    )
    clips = []
    for arm in spec.get("arms", args.arms):
        nf, flags = parse_arm(arm)
        kf_win = args.win if spec.get("kf_per_window", args.kf_per_window) else None
        if kf_win and (cond_mode not in {"end", "frame0"} or (cond_mode == "frame0" and not also_end)):
            raise SystemExit(f"{spec['name']}: --kf-per-window needs an end image (--cond end, or frame0 --also-end)")
        if kf_win and not (args.fast and "win" in flags):
            raise SystemExit(f"{spec['name']}: --kf-per-window is implemented for the win arm with --fast only")
        frames = image_frames(cond_mode, also_end, nf, shift, args.end_gap, kf_win)
        frames = [250] if "kf250" in flags else [0] if "kf0" in flags else [] if "kfnone" in flags else frames
        clip = {
            "name": spec["name"],
            "suite": arm,
            "num_frames": nf,
            "attn_mode": sorted(flags & {*ATTN_FLAGS, "loccap"}),
            "glosses": spec["glosses"],
            "spans": spec["spans"],
            "candidates": [list(sp) for sp in spec["spans"]],
            "positions": ["within81" if s1 <= 80 else "beyond81" for _, s1 in spec["spans"]],
            "scale": spec.get("scale", 1.0),
            "cond_image": spec["cond_image"],
            "cond_frame_idx": frames[0] if frames else None,
            "image_frames": frames,
            "language": lang,
            "shift": shift,
            "prompt": build_spots_prompt(
                spots,
                seed=spec["prompt_seed"],
                mouthings=mouthings,
                sorted_p=args.sorted_p,
                language=lang,
                shift=shift,
                reference=ref_mode(spots),
            ),
            "seed": spec["seed"],
            "words": words,
        }
        if kf_win and not flags & {"kf250", "kf0", "kfnone"}:
            clip["kf_windows"] = [[f, s] for f, s in window_keyframes(nf, shift, args.end_gap, kf_win)]
        if any(refs):
            clip["refs"] = [r for r in refs if r]
            clip["ref_spans"] = [[s0 + shift, s1 + shift] for r, (s0, s1) in zip(refs, spec["spans"], strict=True) if r]
        if "loccap" in flags:
            clip["local"] = local_captions(
                spots,
                mouthings,
                nf,
                args.cap_reach,
                spec["prompt_seed"],
                win=args.win if args.cap_window and flags & {"win", "winnear"} else None,
                sorted_p=args.sorted_p,
                language=lang,
                shift=shift,
            )
        clips.append(clip)
    return clips


def build_plan(args: argparse.Namespace, vocab: dict) -> list[dict]:
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    if args.custom is not None:
        return custom_plan(args, vocab)
    arms = {a: parse_arm(a) for a in args.arms}
    k81 = max(1, round(args.glosses_per_81))
    per_arm_k = {
        a: k81 if "cap81" in f else max(1, round(args.glosses_per_81 * (n - 1) / 80)) for a, (n, f) in arms.items()
    }
    pool = sorted(g for g, v in vocab.items() if "200+" in v["groups"])
    clips = []
    for i in range(args.n_scenarios):
        rng = random.Random(args.seed ^ zlib.crc32(f"scenario{i}".encode()))
        glosses = rng.sample(pool, max(per_arm_k.values()))
        scen = f"s{i:02d}"
        png = qe.REF_SIGNERS[qe.cond_choice(scen, len(qe.REF_SIGNERS))]
        for arm, (nf, flags) in arms.items():
            gs = glosses[: per_arm_k[arm]]
            lay_nf = 81 if "cap81" in flags else nf
            spans, _, scale = sg.layout([vocab[g]["span_len"] for g in gs], ep.PACK_GAP, ep.PACK_START, 3, lay_nf)
            spots = [
                {
                    "gloss": g,
                    "start": s0,
                    "end": s1,
                    **({"caption": vocab[g]["caption"]} if vocab[g].get("caption") else {}),
                }
                for g, (s0, s1) in zip(gs, spans, strict=True)
            ]
            cond = {"auto": nf + 169, "frame0": 0, "none": None}[args.cond]
            cond = 250 if "kf250" in flags else 0 if "kf0" in flags else None if "kfnone" in flags else cond
            clips.append(
                {
                    "name": scen,
                    "suite": arm,
                    "num_frames": nf,
                    "attn_mode": sorted(flags & {*ATTN_FLAGS, "loccap"}),
                    "glosses": gs,
                    "spans": spans,
                    "candidates": [list(s) for s in spans],
                    "positions": ["within81" if s1 <= 80 else "beyond81" for _, s1 in spans],
                    "scale": scale,
                    "cond_image": str(png),
                    "cond_frame_idx": cond,
                    "prompt": build_spots_prompt(spots, seed=zlib.crc32(scen.encode()), mouthings=[]),
                    "seed": qe.clip_seed(scen, args.seed),
                }
            )
            if "loccap" in flags:
                clips[-1]["local"] = local_captions(spots, [], nf, args.cap_reach, zlib.crc32(scen.encode()))
    return clips


class AttnProbe:
    """Swaps every block's video self-attention callable; per forward it reads token times from the Modality."""

    def __init__(
        self, fps: float, band: float, logn_ref: int, stat_layers: list[int], win: int = 10, fast: bool = False
    ) -> None:
        self.fps, self.band, self.logn_ref, self.stat_layers, self.win = fps, band, logn_ref, set(stat_layers), win
        self.fast = fast  # win / loccap as gathered per-window and per-caption attention, no N x N mask
        self.win_frames = None
        self.xspans = None
        self.modes: set[str] = set()
        self.num_frames = 0
        self.step = -1
        self.stats: dict = {}
        self.local: dict | None = None
        self.ctx_group = None
        self.shift = 0
        self.kf_windows = None
        self.groups = self.xgroups = None

    def start_clip(
        self, modes: list[str], num_frames: int, local: dict | None = None, shift: int = 0, kf_windows: list | None = None
    ) -> None:
        self.modes, self.num_frames, self.step, self.stats = set(modes), num_frames, -1, {}
        self.shift = shift  # RoPE time of every token after time 0 is +shift; windows are read in video frames
        self.kf_windows = kf_windows  # [[image frame, window start], ...]: each window sees only its own end image
        self.local = local if "loccap" in self.modes else None
        self.ctx_group = None

    def wrap_prompt_encoder(self, pipe: object) -> None:
        """Encode each local caption on its own and concatenate, so every token sees a whole single-prompt context."""
        import torch  # noqa: PLC0415

        inner = pipe.prompt_encoder
        probe = self

        class LocalPromptEncoder:
            def __call__(self, prompts: list[str], **kw: object) -> list:
                if probe.local is None:
                    return inner(prompts, **kw)
                prompts_w = [g["prompt"] for g in probe.local["groups"]]  # 1024 tokens each, rows independent
                n = getattr(probe, "prompt_chunk", 0) or len(prompts_w)  # --prompt-chunk: Gemma batches of n (memory)
                outs = [o for i in range(0, len(prompts_w), n) for o in inner(prompts_w[i : i + n], **kw)]
                lens = torch.tensor([o.video_encoding.shape[1] for o in outs])
                probe.ctx_group = torch.repeat_interleave(torch.arange(len(outs)), lens)
                audio = None if outs[0].audio_encoding is None else torch.cat([o.audio_encoding for o in outs], 1)
                cat = type(outs[0])(
                    torch.cat([o.video_encoding for o in outs], 1),
                    audio,
                    torch.cat([o.attention_mask for o in outs], -1),
                )
                return [cat]

            def __getattr__(self, name: str) -> object:
                return getattr(inner, name)

        pipe.prompt_encoder = LocalPromptEncoder()

    def install(self, x0_model: object) -> None:
        vm = x0_model.velocity_model
        if getattr(vm, "_length_probe", False):
            return
        vm._length_probe = True
        vm.register_forward_pre_hook(lambda _m, a: self._on_forward(a[0]))
        for i, block in enumerate(vm.transformer_blocks):
            attn = block.attn1
            fn = self._wrap(i, attn.attention_function, attn.masked_attention_function)
            attn.attention_function = attn.masked_attention_function = fn
            x = block.attn2
            fx = self._wrap_cross(x.attention_function, x.masked_attention_function)
            x.attention_function = x.masked_attention_function = fx

    def _on_forward(self, video: object) -> None:
        import torch  # noqa: PLC0415

        self.step += 1
        pos = video.positions[0, 0].float() * self.fps
        if self.shift:
            pos = torch.where(pos[:, :1] > 0, pos - self.shift, pos)
        mid, width = pos.mean(-1), pos[:, 1] - pos[:, 0]
        self.anchor = width < 1.5
        self.outside = (mid < 0) | (mid > self.num_frames - 0.5)
        keys, self.frame_of = torch.unique(torch.round(mid * 4) / 4, return_inverse=True)
        self.frame_mid = keys
        self.n_frames = len(keys)
        self.frame_anchor = torch.zeros(len(keys), dtype=torch.bool, device=mid.device)
        self.frame_anchor[self.frame_of[self.anchor]] = True
        self.frame_outside = torch.zeros_like(self.frame_anchor)
        self.frame_outside[self.frame_of[self.outside]] = True
        self.onehot = torch.nn.functional.one_hot(self.frame_of, len(keys)).float()
        self.bias = None
        self.win_frames = self.xspans = self.xbias = None
        self.groups = self.xgroups = None
        self.logn_scale = 1.0
        self.kfw = torch.full_like(self.frame_of, -1)  # window start of each per-window image token, -1 elsewhere
        if self.kf_windows:
            kf = torch.tensor(self.kf_windows, device=mid.device, dtype=mid.dtype)
            cand = ((width - 1).abs() < 1e-3) & (mid > 1)  # exact one-frame tokens: stretched in-context latents never match
            d = (mid[cand, None] - (kf[None, :, 0] - self.shift + 0.5)).abs()
            near, j = d.min(1)
            idx = cand.nonzero().squeeze(1)[near <= 0.05]
            counts = torch.bincount(j[near <= 0.05], minlength=len(kf))
            n0 = int((self.anchor & (mid < 1)).sum())
            if not bool((counts == n0).all()):
                raise RuntimeError(f"per-window images: token counts {counts.unique().tolist()} vs frame 0's {n0}")
            self.kfw[idx] = kf[j[near <= 0.05], 1].long()
            if not (self.fast and self._setup_grouped(mid)):
                raise RuntimeError("per-window images need the grouped win path (--fast, win arm)")
            return
        if self.fast and (self._setup_fast(mid) or self._setup_grouped(mid)):
            return
        if self.modes & {"band", "win", "winnear", "anchor"}:
            allowed = torch.ones(len(mid), len(mid), dtype=torch.bool, device=mid.device)
            if "band" in self.modes:
                allowed = (
                    ((mid[:, None] - mid[None, :]).abs() <= self.band) | self.anchor[None, :] | self.outside[:, None]
                )
            if self.modes & {"win", "winnear"}:
                n_lat = (self.num_frames - 1) // 8 + 1
                lat = torch.where(mid < 1, 0, torch.round((mid + 3) / 8)).long().clamp(0, n_lat - 1)
                start = (lat - self.win // 2).clamp(1, max(1, n_lat - self.win))
                inwin = (lat[None, :] >= start[:, None]) & (lat[None, :] < start[:, None] + self.win)
                frame0 = self.anchor & ~self.outside
                see0 = (start == 1) if "winnear" in self.modes else torch.ones_like(start, dtype=torch.bool)
                first = (lat[None, :] <= self.win) | self.outside[None, :]
                allowed = torch.where(
                    self.outside[:, None],
                    first,
                    inwin | (frame0[None, :] & see0[:, None]) | (self.outside[None, :] & self.anchor[None, :]),
                )
                allowed |= frame0[:, None] & first
            bias = torch.zeros(allowed.shape, device=mid.device).masked_fill(~allowed, float("-inf"))
            if "anchor" in self.modes:
                boost = (allowed.sum(-1).float() / self.logn_ref).log().clamp_min(0).masked_fill(self.outside, 0)
                bias[:, self.anchor] += boost[:, None]
            self.bias = bias[None, None]
        self.logn_scale = math.log(len(mid)) / math.log(self.logn_ref) if "logn" in self.modes else 1.0
        self.xbias = None
        if self.local is not None:
            lat = (
                torch.where(mid < 1, 0, torch.round((mid + 3) / 8)).long().clamp(0, len(self.local["latent_group"]) - 1)
            )
            tok_group = torch.tensor(self.local["latent_group"], device=mid.device)[lat]
            ctx = self.ctx_group.to(mid.device)
            allowed = (tok_group[:, None] == ctx[None, :]) | self.outside[:, None]
            self.xbias = torch.zeros(allowed.shape, device=mid.device).masked_fill(~allowed, float("-inf"))[None, None]

    def _setup_fast(self, mid: object) -> bool:
        """Index tables for the gathered path; False (dense masks) unless the layout is frame-major and uniform."""
        import torch  # noqa: PLC0415

        if self.modes - {"win", "loccap"} or "win" not in self.modes or self.outside.any():
            return False
        n_lat = (self.num_frames - 1) // 8 + 1
        if n_lat <= self.win:  # the window table would index past the last latent; the grouped path handles it
            return False
        lat = torch.where(mid < 1, 0, torch.round((mid + 3) / 8)).long().clamp(0, n_lat - 1)
        tpf = len(mid) // n_lat
        frame_major = torch.arange(n_lat, device=lat.device).repeat_interleave(tpf)
        if tpf * n_lat != len(mid) or not torch.equal(lat, frame_major):
            return False
        start = (torch.arange(n_lat) - self.win // 2).clamp(1, max(1, n_lat - self.win))
        frames = start[:, None] + torch.arange(self.win)
        self.win_frames = torch.cat([torch.zeros(n_lat, 1, dtype=torch.long), frames], 1)
        self.tpf, self.n_lat = tpf, n_lat
        if self.local is not None:
            bounds = torch.cumsum(torch.bincount(self.ctx_group), 0).tolist()
            self.xspans = [
                (g["latents"][0] * tpf, (g["latents"][1] + 1) * tpf, bounds[i - 1] if i else 0, bounds[i])
                for i, g in enumerate(self.local["groups"])
            ]
        return True

    def _setup_grouped(self, mid: object) -> bool:
        """win (+ loccap) with tokens off the frame-major grid (appended images, in-context clips): exact, by key set."""
        import torch  # noqa: PLC0415

        if self.modes - {"win", "loccap"} or "win" not in self.modes:
            return False
        n_lat = (self.num_frames - 1) // 8 + 1
        lat = torch.where(mid < 1, 0, torch.round((mid + 3) / 8)).long().clamp(0, n_lat - 1)
        start = (lat - self.win // 2).clamp(1, max(1, n_lat - self.win))
        kfw = self.kfw.to(mid.device)
        iskf = kfw >= 0  # per-window images: seen by (and seeing) their own window only, frame 0 of window 1 too
        outside = self.outside & ~iskf
        frame0 = self.anchor & ~self.outside & ~iskf
        special = frame0 | outside  # frame 0 and outside tokens read the first window and every outside token
        always = frame0 | (outside & self.anchor)
        first = kfw == min(kfw[iskf].tolist(), default=-2)
        pairs = [(special.nonzero().squeeze(1), (((lat <= self.win) & ~iskf) | outside | first).nonzero().squeeze(1))]
        for s0 in start[~special & ~iskf].unique().tolist():
            keys = (always | ((lat >= s0) & (lat < s0 + self.win) & ~iskf) | (kfw == s0)).nonzero().squeeze(1)
            pairs.append((((start == s0) & ~special & ~iskf).nonzero().squeeze(1), keys))
            if iskf.any():
                pairs.append(((kfw == s0).nonzero().squeeze(1), keys))
        buckets: dict = {}
        for q, k in pairs:
            if len(q):
                buckets.setdefault((len(q), len(k)), []).append((q, k))
        self.groups = [(torch.stack([q for q, _ in b]), torch.stack([k for _, k in b])) for b in buckets.values()]
        if self.local is not None:
            bounds = [0, *torch.cumsum(torch.bincount(self.ctx_group), 0).tolist()]
            lg = torch.tensor(self.local["latent_group"], device=mid.device)
            tg = lg[lat.clamp(max=len(lg) - 1)]
            tg[iskf] = lg[(kfw[iskf] + self.win // 2).clamp(max=min(n_lat, len(lg)) - 1)]  # its window's caption
            xg = [(((tg == i) & ~outside).nonzero().squeeze(1), bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
            xg.append((outside.nonzero().squeeze(1), 0, bounds[-1]))
            self.xgroups = [x for x in xg if len(x[0])]
        return True

    def _grouped(self, plain: object, q, k, v, heads: int, chunk: int = 16):  # noqa: ANN001, ANN202
        """Queries that share a key set in one batched call per (queries, keys) shape."""
        import torch  # noqa: PLC0415

        b, _, hd = q.shape
        out = None
        for qi, ki in self.groups:
            for c0 in range(0, len(qi), chunk):
                qq, kk = qi[c0 : c0 + chunk].to(q.device), ki[c0 : c0 + chunk].to(q.device)
                g, lq, lk = qq.shape[0], qq.shape[1], kk.shape[1]
                o = plain(
                    q[:, qq.flatten()].view(b, g, lq, hd).reshape(b * g, lq, hd),
                    k[:, kk.flatten()].view(b, g, lk, hd).reshape(b * g, lk, hd),
                    v[:, kk.flatten()].view(b, g, lk, hd).reshape(b * g, lk, hd),
                    heads,
                )
                if out is None:  # plain may return another dtype than q (bf16 attention on fp32 inputs)
                    out = q.new_empty(q.shape, dtype=o.dtype)
                out[:, qq.flatten()] = o.view(b, g * lq, hd)
        return out

    def _windowed(self, plain: object, q, k, v, heads: int, chunk: int = 16):  # noqa: ANN001, ANN202
        """Each latent frame's queries against frame 0 + its window's keys, a chunk of frames per batched call."""
        import torch  # noqa: PLC0415

        b, n, hd = q.shape
        t, f = self.tpf, self.n_lat
        qf, kf, vf = (x.view(b, f, t, hd) for x in (q, k, v))
        out = torch.empty_like(qf)
        idx = self.win_frames.to(q.device)
        for c0 in range(0, f, chunk):
            ix = idx[c0 : c0 + chunk]
            c = len(ix)
            kk = kf[:, ix].reshape(b * c, -1, hd)
            vv = vf[:, ix].reshape(b * c, -1, hd)
            out[:, c0 : c0 + c] = plain(qf[:, c0 : c0 + c].reshape(b * c, t, hd), kk, vv, heads).view(b, c, t, hd)
        return out.view(b, n, hd)

    def _wrap_cross(self, plain: object, masked: object) -> object:
        import torch  # noqa: PLC0415

        def fn(q, k, v, heads, mask=None):  # noqa: ANN001, ANN202
            if self.xgroups is not None:
                out = None
                for qi, c0, c1 in self.xgroups:
                    qi = qi.to(q.device)
                    if mask is None:
                        o = plain(q[:, qi], k[:, c0:c1], v[:, c0:c1], heads)
                    else:
                        m = mask[..., c0:c1]
                        m = m[..., qi, :] if m.shape[-2] == q.shape[1] else m
                        o = masked(q[:, qi], k[:, c0:c1], v[:, c0:c1], heads, m)
                    if out is None:
                        out = q.new_empty(q.shape, dtype=o.dtype)
                    out[:, qi] = o
                return out
            if self.xspans is not None:
                out = torch.empty_like(q)
                for a, z, c0, c1 in self.xspans:
                    if mask is None:
                        out[:, a:z] = plain(q[:, a:z], k[:, c0:c1], v[:, c0:c1], heads)
                    else:
                        m = mask[..., c0:c1]
                        m = m[..., a:z, :] if m.shape[-2] == q.shape[1] else m
                        out[:, a:z] = masked(q[:, a:z], k[:, c0:c1], v[:, c0:c1], heads, m)
                return out
            bias = self.xbias.to(q.dtype) if self.xbias is not None else None
            if mask is not None:
                bias = mask if bias is None else mask + bias
            return plain(q, k, v, heads) if bias is None else masked(q, k, v, heads, bias)

        return fn

    def _wrap(self, layer: int, plain: object, masked: object) -> object:
        import torch  # noqa: PLC0415

        def fn(q, k, v, heads, mask=None):  # noqa: ANN001, ANN202
            if self.win_frames is not None and mask is None:
                return self._windowed(plain, q, k, v, heads)
            if self.groups is not None and mask is None:
                return self._grouped(plain, q, k, v, heads)
            if self.kf_windows:
                raise RuntimeError("per-window images reached the dense path (attention mask given)")
            if self.logn_scale != 1.0:
                q = q * self.logn_scale
            bias = self.bias.to(q.dtype) if self.bias is not None else None
            if mask is not None:
                bias = mask if bias is None else mask + bias
            if layer in self.stat_layers:
                with torch.autocast("cuda", enabled=False):
                    self._record(layer, q, k, heads, bias)
            return plain(q, k, v, heads) if bias is None else masked(q, k, v, heads, bias)

        return fn

    def _record(self, layer: int, q, k, heads: int, bias) -> None:  # noqa: ANN001
        import torch  # noqa: PLC0415

        t = q.shape[1]
        d = q.shape[2] // heads
        qh = q[0].view(t, heads, d).transpose(0, 1).float()
        kh = k[0].view(t, heads, d).transpose(0, 1).float()
        f = self.n_frames
        m_sum = torch.zeros(heads, f, f, device=q.device)
        h_sum = torch.zeros(heads, f, device=q.device)
        b2 = None if bias is None else bias[0, 0].float()
        for c0 in range(0, t, 512):
            logits = qh[:, c0 : c0 + 512] @ kh.transpose(1, 2) / math.sqrt(d)
            if b2 is not None:
                logits = logits + (b2 if b2.shape[0] == 1 else b2[c0 : c0 + 512])
            p = logits.softmax(-1)
            ent = -(p * p.clamp_min(1e-30).log()).sum(-1)
            fq = self.frame_of[c0 : c0 + 512]
            m_sum.index_add_(1, fq, p @ self.onehot)
            h_sum.index_add_(1, fq, ent)
        count = torch.bincount(self.frame_of, minlength=f).clamp_min(1).float()
        self.stats[(self.step, layer)] = (
            (m_sum / count[None, :, None]).half().cpu().numpy(),
            (h_sum / count[None]).cpu().numpy(),
        )

    def save(self, path: Path, n_tokens: int) -> None:
        keys = sorted(self.stats)
        steps = sorted({s for s, _ in keys})
        layers = sorted({ly for _, ly in keys})
        mass = np.stack([np.stack([self.stats[(s, ly)][0] for ly in layers]) for s in steps])
        ent = np.stack([np.stack([self.stats[(s, ly)][1] for ly in layers]) for s in steps])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mass=mass,
            entropy=ent,
            steps=np.array(steps),
            layers=np.array(layers),
            frame_mid=self.frame_mid.cpu().numpy(),
            frame_anchor=self.frame_anchor.cpu().numpy(),
            frame_outside=self.frame_outside.cpu().numpy(),
            n_tokens=n_tokens,
        )


SHIFT = {"frames": 0}  # caption shift of the clip being rendered


def install_shift() -> None:
    """Latents 1.. start SHIFT frames later in RoPE time, latent 0 stays at 0 (training's caption shift)."""
    import dataclasses  # noqa: PLC0415

    from ltx_core.tools import VideoLatentTools  # noqa: PLC0415

    if getattr(VideoLatentTools, "_shift_installed", False):
        return
    create = VideoLatentTools.create_initial_state

    def shifted(self: object, *a: object, **k: object) -> object:
        st = create(self, *a, **k)
        if SHIFT["frames"]:
            pos = st.positions.clone()
            later = pos[:, 0, :, 0] > 0
            pos[:, 0][later] += SHIFT["frames"] / self.fps
            st = dataclasses.replace(st, positions=pos)
        return st

    VideoLatentTools.create_initial_state = shifted
    VideoLatentTools._shift_installed = True


def render(args: argparse.Namespace) -> None:  # noqa: PLR0915
    qe.RESOLUTION = sg.RESOLUTION = args.res  # output side; the pipeline is asked for 2x and stops at stage 1
    ckpt = qe.resolve_checkpoint(args.lora, args.step)
    vocab = json.loads(args.vocab_json.read_text())
    plan = build_plan(args, vocab)
    i_shard, n_shards = map(int, args.shard.split("/"))
    out = args.out or ckpt.parent.parent / "length_probe" / ckpt.stem.replace("lora_weights_step_", "step") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ep.write_json_atomic(
        out / "manifest.json",
        {
            "checkpoint": str(ckpt),
            "lora_strength": args.lora_strength,
            "seed": args.seed,
            "fps": qe.FPS,
            "resolution": qe.RESOLUTION,
            "band": args.band,
            "logn_ref": args.logn_ref,
            "cond": args.cond,
            "vocab": vocab,
            "clips": plan,
        },
    )
    for c in plan[: len(args.arms)]:
        logger.info("%s %s: %d frames %s | %s", c["suite"], c["name"], c["num_frames"], c["spans"], c["prompt"])
        for g in (c.get("local") or {"groups": []})["groups"][:2]:
            logger.info("  window caption, latents %s: %s", g["latents"], g["prompt"].replace("\n", " | "))
    todo = [c for c in plan[i_shard::n_shards] if not ep.clip_path(out, c).exists()]
    logger.info("%d clips planned, %d to render -> %s", len(plan), len(todo), out)
    if args.dry_run or not todo:
        return

    import torch  # noqa: PLC0415

    pipe = qe.build_pipeline(ckpt, args.precision, args.text_encoder_8bit, args.lora_strength)
    tap = None
    if args.pose_head:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "readout"))
        from laststep import PoseTap, parse_heads  # noqa: PLC0415

        tap = PoseTap(parse_heads(args.pose_head))
        tap.attach(pipe)
    icl_md = qe.icl_metadata(ckpt) if any(c.get("refs") for c in todo) else {}
    install_shift()
    probe = AttnProbe(float(qe.FPS), args.band, args.logn_ref, args.stat_layers, args.win, fast=args.fast)
    probe.prompt_chunk = args.prompt_chunk
    build = pipe.stage._build_transformer

    tm = {"prompt": 0.0, "denoise": 0.0, "write": 0.0, "nfe": 0}

    def sync_now() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def instrumented(*a: object, **k: object) -> object:
        model = build(*a, **k)
        probe.install(model)
        vm = model.velocity_model
        if not getattr(vm, "_bench_hooks", False):
            vm._bench_hooks = True
            vm.register_forward_pre_hook(lambda *_: tm.__setitem__("_t", sync_now()))

            def _done(*_: object) -> None:  # must return None: a forward hook's return value replaces the output
                tm["denoise"] += sync_now() - tm["_t"]
                tm["nfe"] += 1

            vm.register_forward_hook(_done)
        return model

    def timed(fn: object, key: str) -> object:
        def call(*a: object, **k: object) -> object:
            t = sync_now()
            r = fn(*a, **k)
            tm[key] += sync_now() - t
            return r

        return call

    from ltx_pipelines.utils import media_io  # noqa: PLC0415

    media_io.encode_video = timed(media_io.encode_video, "write")
    sg.overlay_progress = timed(sg.overlay_progress, "write")
    pipe.stage._build_transformer = instrumented
    probe.wrap_prompt_encoder(pipe)
    local_encoder = pipe.prompt_encoder
    pipe.prompt_encoder = type(
        "TimedPromptEncoder",
        (),
        {
            "__call__": lambda _self, *a, **k: timed(local_encoder, "prompt")(*a, **k),
            "__getattr__": lambda _self, name: getattr(local_encoder, name),
        },
    )()
    for c in todo:
        path = ep.clip_path(out, c)
        path.parent.mkdir(exist_ok=True)
        probe.start_clip(c["attn_mode"], c["num_frames"], c.get("local"), c.get("shift", 0), c.get("kf_windows"))
        SHIFT["frames"] = c.get("shift", 0)
        if tap:
            tap.start_clip(c["num_frames"], qe.RESOLUTION)
        extra = None
        if c.get("refs"):
            if args.ref_root is None:
                raise SystemExit(f"{c['name']} has in-context clips: pass --ref-root")
            extra = qe.reference_conditionings(c["refs"], c["ref_spans"], args.ref_root, icl_md)
        tm.update(prompt=0.0, denoise=0.0, write=0.0, nfe=0)
        torch.cuda.reset_peak_memory_stats()
        t0 = sync_now()
        sg.generate(
            pipe,
            c["prompt"],
            Path(c["cond_image"]),
            c.get("image_frames", c["cond_frame_idx"]),
            c["spans"],
            c.get("words", c["glosses"]),
            c["num_frames"],
            path.with_suffix(""),
            c["seed"],
            extra_conditionings=extra,
        )
        if tap:
            tap.save(path.with_suffix(".pose.pt"), {"name": c["name"], "spans": c["spans"], "glosses": c["glosses"]})
        total = sync_now() - t0
        if probe.stats:  # the fast path records no attention stats
            probe.save(out / "attn" / c["suite"] / f"{c['name']}.npz", int(probe.frame_of.numel()))
        rec = {
            "suite": c["suite"],
            "name": c["name"],
            "frames": c["num_frames"],
            "res": qe.RESOLUTION,
            "precision": args.precision,
            "te_8bit": args.text_encoder_8bit,
            "fast": args.fast,
            "gpu": torch.cuda.get_device_name(),
            "total_s": total,
            "prompt_s": tm["prompt"],
            "denoise_s": tm["denoise"],
            "nfe": tm["nfe"],
            "write_s": tm["write"],
            "decode_other_s": total - tm["prompt"] - tm["denoise"] - tm["write"],
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "captions": len(c["local"]["groups"]) if c.get("local") else 1,
        }
        with (out / "bench.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        logger.info(
            "%s %s: %.1f s (prompt %.1f, denoise %.1f over %d NFE, decode+cond %.1f, write %.1f), peak %.1f GiB",
            c["suite"],
            c["name"],
            total,
            tm["prompt"],
            tm["denoise"],
            tm["nfe"],
            rec["decode_other_s"],
            tm["write"],
            rec["peak_gib"],
        )


def attn_metrics(npz: Path, clip: dict, band: float) -> dict:
    """Head- and step-averaged self-attention shares for one clip, per layer."""
    z = np.load(npz)
    mass = z["mass"].astype(np.float32).mean(axis=(0, 2))  # layers x F x F
    ent = z["entropy"].mean(axis=(0, 2))
    mid, anchor, outside = z["frame_mid"], z["frame_anchor"], z["frame_outside"]
    gen = ~outside & (mid > 1)
    far = gen & (mid > 80)
    frame0 = (~outside) & anchor
    span_of = np.full(len(mid), -1)
    for i, (s0, s1) in enumerate(clip["spans"]):
        span_of[(mid >= s0) & (mid <= s1 + 1) & ~outside] = i
    dist = np.abs(mid[:, None] - mid[None, :])
    in_spans = span_of >= 0
    same = (span_of[:, None] == span_of[None, :]) & in_spans[:, None] & in_spans[None, :]
    other = (span_of[:, None] != span_of[None, :]) & in_spans[:, None] & in_spans[None, :]
    out = {"layers": z["layers"].tolist(), "n_tokens": int(z["n_tokens"])}
    rows = []
    for li in range(mass.shape[0]):
        m = mass[li]
        q_span = in_spans & gen
        rows.append(
            {
                "frame0": float(m[gen][:, frame0].sum(1).mean()),
                "frame0_far": float(m[far][:, frame0].sum(1).mean()) if far.any() else float("nan"),
                "keyframe": float(m[gen][:, outside].sum(1).mean()) if outside.any() else float("nan"),
                "beyond_band": float((m * ((dist > band) & ~anchor[None, :]))[gen].sum(1).mean()),
                "own_span": float((m * same)[q_span].sum(1).mean()) if q_span.any() else float("nan"),
                "other_span": float((m * other)[q_span].sum(1).mean()) if q_span.any() else float("nan"),
                "entropy": float(ent[li][gen].mean()),
            }
        )
    out["rows"] = rows
    return out


def summarize(args: argparse.Namespace) -> None:
    warnings.simplefilter("ignore", RuntimeWarning)
    out = args.out
    m = json.loads((out / "manifest.json").read_text())
    band = m["band"]
    suites = list(dict.fromkeys(c["suite"] for c in m["clips"]))
    per_target = out / "signmatch_eval" / "per_target.csv"
    if per_target.exists():
        rows = list(csv.DictReader(per_target.open()))
        sys.stdout.write("SignMatch (1000-way), span top-1/3/10 | best-window top-1/3/10, by position\n")
        for s in suites:
            for pos in ("all", "within81", "beyond81"):
                r = [x for x in rows if x["suite"] == s and (pos == "all" or x["position"] == pos)]
                if not r:
                    continue
                sp = [int(x["span_rank"]) for x in r]
                bw = [int(x["rank"]) for x in r]
                fmt = "/".join(f"{100 * np.mean([v <= k for v in sp]):.0f}" for k in (1, 3, 10))
                fmt2 = "/".join(f"{100 * np.mean([v <= k for v in bw]):.0f}" for k in (1, 3, 10))
                sys.stdout.write(f"  {s:12s} {pos:9s} n={len(r):3d}  span {fmt:>11s} | best {fmt2:>11s}\n")
    else:
        sys.stdout.write(f"(no {per_target}; run signmatch_eval.py on {out} first)\n")

    keys = ["frame0", "frame0_far", "keyframe", "beyond_band", "own_span", "other_span", "entropy"]
    sys.stdout.write(
        f"\nSelf-attention, mean over clips/steps/heads/layers (beyond_band = mass past +-{band:g} frames)\n"
    )
    sys.stdout.write(f"  {'suite':12s} {'tokens':>6s} " + " ".join(f"{k:>11s}" for k in keys) + "\n")
    per_layer = {}
    for s in suites:
        mets = [
            attn_metrics(out / "attn" / s / f"{c['name']}.npz", c, band)
            for c in m["clips"]
            if c["suite"] == s and (out / "attn" / s / f"{c['name']}.npz").exists()
        ]
        if not mets:
            continue
        arr = np.array([[[r[k] for k in keys] for r in x["rows"]] for x in mets])  # clips x layers x keys
        per_layer[s] = (mets[0]["layers"], np.nanmean(arr, axis=0))
        vals = np.nanmean(arr, axis=(0, 1))
        sys.stdout.write(
            f"  {s:12s} {mets[0]['n_tokens']:6d} " + " ".join(f"{v:11.4f}" for v in vals) + f"   (n={len(mets)})\n"
        )
    for k in ("frame0", "other_span", "entropy"):
        sys.stdout.write(f"\n{k} by layer\n")
        for s, (layers, a) in per_layer.items():
            j = keys.index(k)
            sys.stdout.write(f"  {s:12s} " + " ".join(f"{ly:>3d}:{a[i, j]:.3f}" for i, ly in enumerate(layers)) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("lora", type=Path)
    r.add_argument("--step", type=int, default=None)
    r.add_argument("--vocab-json", type=Path, default=qe.REPO_ROOT / "data/subsets/bsl1000/vocab.json")
    r.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    r.add_argument("--n-scenarios", type=int, default=10)
    r.add_argument(
        "--glosses-per-81", type=float, default=2.0, help="gloss density; an arm of n frames gets ~k*(n-1)/80"
    )
    r.add_argument("--cond", default="auto", choices=["auto", "frame0", "end", "none"], help="auto = image at frames+169")
    r.add_argument("--also-end", action="store_true", help="frame0 plus the image at last frame + shift + end gap")
    r.add_argument("--end-gap", type=int, default=100, help="frames between the video's last frame and the end image")
    r.add_argument("--kf-per-window", action="store_true", help="one end image per attention window, seen by it alone")
    r.add_argument("--prompt-chunk", type=int, default=0, help="encode window captions in Gemma batches of N (0 = one)")
    r.add_argument("--shift", type=int, default=0, help="caption shift T (default setting: 8); spec 'shift' overrides")
    r.add_argument("--language", default="bsl", choices=["bsl", "asl"], help="spec 'language' overrides")
    r.add_argument("--ref-root", type=Path, default=None, help="in-context clip store for spec 'refs'")
    r.add_argument("--shard", default="0/1", help="i/n: render every n-th video from the i-th")
    r.add_argument("--band", type=float, default=77.0, help="pixel frames; 77 covers every pair inside 81 frames")
    r.add_argument("--win", type=int, default=10, help="generated latents per window (training: 10 plus frame 0)")
    r.add_argument("--logn-ref", type=int, default=3072, help="keys at training length (81 frames + one keyframe)")
    r.add_argument("--stat-layers", type=int, nargs="+", default=[0, 6, 12, 18, 24, 30, 36, 42, 47])
    r.add_argument("--lora-strength", type=float, default=1.0)
    r.add_argument("--cap-reach", type=float, default=40.0, help="pixel frames either side of a token (loccap)")
    r.add_argument("--cap-window", action="store_true", help="loccap + win: caption the signs in each token's window")
    r.add_argument("--sorted-p", type=float, default=0.0, help="caption clauses in time order (1 = always, inference)")
    r.add_argument("--custom", type=Path, default=None, help="one sequence spec (JSON) instead of random scenarios")
    r.add_argument("--seed", type=int, default=qe.SEED)
    r.add_argument("--fast", action="store_true", help="win/loccap by gathered windows + per-caption attention (exact)")
    r.add_argument("--res", type=int, default=512, help="output side (512 = the training grid, 1024 the default look)")
    r.add_argument("--precision", default="int8-quanto", choices=["bf16", "int8-quanto", "fp8-quanto"])
    r.add_argument("--text-encoder-8bit", action="store_true")
    r.add_argument("--pose-head", action="append", nargs="?", const="laststep", default=None,
                   help="pose out of the last distilled step, no extra pass: laststep or name=<pca.pt>,<models.pt>")
    r.add_argument("--tag", default="default")
    r.add_argument("--out", type=Path, default=None)
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("out", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(Path("signfuse/src").expanduser()))
    if args.cmd == "render":
        render(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
