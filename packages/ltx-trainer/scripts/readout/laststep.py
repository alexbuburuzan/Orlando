"""The generator's last distilled step as a readout backbone: block outputs of the forward that draws the final video.

Generation is the paper's single-clip default (generation LoRA on the distilled transformer, 512, int8, 8-bit Gemma,
f0s8k188: image at frame 0 + caption shift 8 + the same image appended at 188, 8 NFE). Its last NFE runs at
sigma 0.421875 and x0 = x - sigma * v, so hooking that forward costs no extra pass. `LastStep.teacher_forced` runs the
same pipeline call on a real clip noised to that sigma (one NFE), which is what the readout heads train on.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.append("signfuse/src")

from ltx_trainer import logger

SIGMA = 0.421875  # last NFE of DISTILLED_SIGMAS
SHIFT = 8
KF_FRAME = 188
FRAMES, LAT, GRID = 81, 11, 16
GENERATION_LORA = Path(
    "checkpoints/ltx/anneal_bslasl_f81/lora_weights_step_33846.safetensors"
)
GROUPS = Path("signfuse/outputs/selections/bsl1000_final_reuse_720p_2026-10-26/groups.json")
REPO = Path(__file__).resolve().parents[4]
POSE_HEAD = (
    REPO / "checkpoints/orlando/readout/pose_laststep/pca.pt",
    REPO / "checkpoints/orlando/readout/pose_laststep/models.pt",
)
HEAD_WIN = 10  # generated latents per head window: the head reads frame 0 + 10 latents = 81 frames


def caption_map() -> dict[str, str]:
    """Gloss label -> its final-group caption word (the words the generator was trained on)."""
    groups = json.loads(GROUPS.read_text())
    return {m: g["caption"] for g in groups.values() for m in g["members"]}


def row_prompt(row: dict, cap: dict[str, str], seed: int = 0) -> str:
    """The render caption for a window's signs: final-group words, every sign mouthed over its span, shift 8.

    Labels outside the generator's vocabulary are `aux` spots (never named), as training captions treat them."""
    import eval_protocol as ep  # noqa: PLC0415
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    signs = sorted(row["signs"], key=lambda s: (s["start"], s["end"]))
    spots, mouthings = [], []
    for i, s in enumerate(signs):
        word = cap.get(s["label"])
        spots.append({"gloss": s["label"], "start": s["start"], "end": s["end"],
                      **({"caption": word} if word else {"aux": True})})  # fmt: skip
        if word:
            f = s["start"] + round(ep.MOUTH_PEAK_REL * (s["end"] - s["start"]))
            mouthings.append({"word": word, "frame": f, "start": f, "spot": i, "span": [s["start"], s["end"]]})
    return build_spots_prompt(spots, seed=seed, mouthings=mouthings, sorted_p=1.0, language="bsl", shift=SHIFT)


def spec_prompt(spec: dict) -> str:
    """The render caption of a length_probe `--custom` spec (as `custom_clips`, sorted clauses, shift 8)."""
    import eval_protocol as ep  # noqa: PLC0415
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    words = spec["captions"]
    spots = [{"gloss": g, "start": s0, "end": s1, **({"caption": w} if w != g else {})}
             for g, w, (s0, s1) in zip(spec["glosses"], words, spec["spans"], strict=True)]  # fmt: skip
    mouthings = [
        {"word": w, "frame": (f := s0 + round(ep.MOUTH_PEAK_REL * (s1 - s0))), "start": f, "spot": i,
         **({"span": [s0, s1]} if spec.get("mouth") == "span" else {})}
        for i, (w, (s0, s1)) in enumerate(zip(words, spec["spans"], strict=True))
    ] if spec.get("mouth") else []  # fmt: skip
    return build_spots_prompt(spots, seed=spec["prompt_seed"], mouthings=mouthings, sorted_p=1.0,
                              language=spec.get("language", "bsl"), shift=SHIFT)  # fmt: skip


class _ForcedStage:
    """Stands in for `pipe.stage`: when `latent` is set, one NFE at SIGMA from that clean latent instead of sampling."""

    def __init__(self, stage: object) -> None:
        self._stage, self.latent = stage, None

    def __getattr__(self, name: str) -> object:
        return getattr(self._stage, name)

    def __call__(self, *a: object, sigmas: torch.Tensor, video: object, **k: object) -> object:
        if self.latent is not None:
            sigmas = torch.tensor([SIGMA, 0.0], dtype=sigmas.dtype, device=sigmas.device)
            video = dataclasses.replace(video, initial_latent=self.latent, noise_scale=SIGMA)
        return self._stage(*a, sigmas=sigmas, video=video, **k)


class _NoDecode:
    """Stands in for `pipe.video_decoder` when no pixels are needed: returns the final latent."""

    def __init__(self, inner: object) -> None:
        self.inner, self.skip, self.last = inner, True, None

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def __call__(self, latent: torch.Tensor, *a: object, **k: object) -> object:
        self.last = latent
        return iter([]) if self.skip else self.inner(latent, *a, **k)


class LastStep:
    """The paper's generation pipeline with forward hooks on `blocks`; `feats` holds the target clip's tokens of the
    latest forward, `[L, 11, 16, 16, 4096]` bf16 on the GPU, and `sigmas` every forward's sigma."""

    def __init__(self, blocks: list[int], lora: Path = GENERATION_LORA, precision: str = "int8-quanto") -> None:
        import eval as qe  # noqa: PLC0415
        import length_probe as lp  # noqa: PLC0415

        self.qe, self.lp, self.blocks = qe, lp, list(blocks)
        qe.RESOLUTION = 512
        self.pipe = qe.build_pipeline(lora, precision, text_encoder_8bit=True)
        lp.install_shift()
        lp.SHIFT["frames"] = SHIFT
        self.stage = _ForcedStage(self.pipe.stage)
        build = self.pipe.stage._build_transformer
        self.pipe.stage._build_transformer = lambda *a, **k: self._hook(build(*a, **k))
        self.pipe.stage = self.stage
        self.decoder = _NoDecode(self.pipe.video_decoder)
        self.pipe.video_decoder = self.decoder
        self.feats: torch.Tensor | None = None
        self.sigmas: list[float] = []
        self.n_tokens = LAT * GRID * GRID
        self.tmp = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / f"laststep_{os.getpid()}"
        self.tmp.mkdir(parents=True, exist_ok=True)
        logger.info(f"last-step backbone: {lora.name}, {precision}, blocks {self.blocks}, "
                    f"ancestral sampler {self.pipe.use_ancestral_sampler}")  # fmt: skip

    def _hook(self, x0_model: object) -> object:
        vm = x0_model.velocity_model
        if getattr(vm, "_laststep", False):
            return x0_model
        vm._laststep = True
        buf: dict[int, torch.Tensor] = {}

        def pre(_m: object, args: tuple, kwargs: dict) -> None:
            video = kwargs.get("video", args[0] if args else None)
            self.sigmas.append(float(video.sigma.flatten()[0]))
            buf.clear()

        def grab(_m: object, _a: object, _k: object, out: tuple, i: int) -> None:
            x = out[0].x
            if x.shape[1] < self.n_tokens:
                raise RuntimeError(f"block {i}: {x.shape[1]} video tokens, fewer than the clip's {self.n_tokens}")
            buf[i] = x[:, : self.n_tokens].detach()

        def post(*_: object) -> None:
            x = torch.stack([buf[i][0] for i in self.blocks])  # target tokens come first, conditioning appended after
            self.feats = x.reshape(len(self.blocks), LAT, GRID, GRID, -1)

        vm.register_forward_pre_hook(pre, with_kwargs=True)
        for i in self.blocks:
            vm.transformer_blocks[i].register_forward_hook(
                lambda m, a, k, o, i=i: grab(m, a, k, o, i), with_kwargs=True
            )
        vm.register_forward_hook(post)
        return x0_model

    def image(self, frame: np.ndarray, key: str) -> Path:
        from PIL import Image  # noqa: PLC0415

        path = self.tmp / f"{hashlib.md5(key.encode()).hexdigest()}.png"
        Image.fromarray(frame).save(path)
        return path

    @torch.inference_mode()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """[81, H, W, 3] uint8 -> the clip latent [1, 128, 11, 16, 16] (the pipeline's own video encoder)."""
        x = frames.cuda().permute(3, 0, 1, 2)[None].float() / 255.0
        x = (x * 2.0 - 1.0).to(torch.bfloat16).contiguous()
        return self.pipe.image_conditioner(lambda enc: enc(x)).to(torch.bfloat16)

    @torch.inference_mode()
    def run(self, prompt: str, png: Path, seed: int, latent: torch.Tensor | None = None) -> torch.Tensor:
        """One f0s8k188 pipeline call; with `latent`, the teacher-forced last step. Returns the last forward's feats."""
        from ltx_pipelines.utils.args import ImageConditioningInput  # noqa: PLC0415

        self.stage.latent, self.sigmas, self.feats = latent, [], None
        try:
            self.last_out = self.pipe(prompt=prompt, seed=seed, height=1024, width=1024, num_frames=FRAMES, frame_rate=float(self.qe.FPS),
                      images=[ImageConditioningInput(str(png), 0, 1.0), ImageConditioningInput(str(png), KF_FRAME, 1.0)],
                      enhance_prompt=False, skip_stage_2=True, generate_audio=False)  # fmt: skip
        finally:
            self.stage.latent = None
        if self.feats is None or abs(self.sigmas[-1] - SIGMA) > 1e-4:
            raise RuntimeError(f"last forward at sigma {self.sigmas[-1:]} (want {SIGMA}); forwards {self.sigmas}")
        return self.feats

    def teacher_forced(self, row: dict, frames: torch.Tensor, cap: dict[str, str]) -> torch.Tensor:
        """A real window noised to SIGMA through the render's last step: its frame 0 as the image, its signs captioned."""
        seed = int(hashlib.md5(row["path"].encode()).hexdigest()[:8], 16)
        png = self.image(frames[0].numpy(), row["path"])
        try:
            return self.run(row_prompt(row, cap), png, seed, latent=self.encode(frames))
        finally:
            png.unlink(missing_ok=True)


class LastStepEncoder:
    """glossing_features.py `--backbone laststep`: [B, L, 11, 16, 16, 4096] per batch of windows."""

    def __init__(self, args: object, device: torch.device) -> None:  # noqa: ARG002
        self.rows = {}
        for split in ("train", "val", "test"):
            with (args.set_dir / f"{split}.jsonl").open() as f:
                self.rows.update({r["path"]: r for r in map(json.loads, filter(str.strip, f))})
        self.cap = caption_map()
        self.model = LastStep(args.blocks, lora=args.lora or GENERATION_LORA, precision=args.quantization)
        self.out_shape = (LAT, args.grid, args.grid, args.pca_out)
        self.dit_seconds, self.n = 0.0, 0
        if args.grid != GRID:
            raise SystemExit("--backbone laststep stores every token (--grid 16)")

    def __call__(self, names: list[str], frames: torch.Tensor, caps: list | None = None) -> torch.Tensor:  # noqa: ARG002
        import time  # noqa: PLC0415

        out = []
        for name, fr in zip(names, frames, strict=True):
            torch.cuda.synchronize()
            t0 = time.time()
            out.append(self.model.teacher_forced(self.rows[name.split("#")[0]], fr, self.cap))
            torch.cuda.synchronize()
            self.dit_seconds += time.time() - t0
            self.n += 1
        return torch.stack(out)


def head_starts(n_lat: int) -> dict[int, int]:
    """Latent (>= 1) -> first latent of the head window that decodes it: length_probe's attention window around it."""
    return {lat: min(max(lat - HEAD_WIN // 2, 1), max(1, n_lat - HEAD_WIN)) for lat in range(1, n_lat)}


def parse_heads(specs: list[str]) -> dict[str, tuple[Path, Path]]:
    """CLI `--pose-head`: `laststep` (the P-pose-laststep head) or `name=<pca.pt>,<models.pt>`."""
    out = {}
    for s in specs:
        name, _, paths = s.partition("=")
        out[name] = POSE_HEAD if not paths and name == "laststep" else tuple(Path(p) for p in paths.split(","))
        if len(out[name]) != 2 or not all(p.is_file() for p in out[name]):
            raise SystemExit(f"--pose-head {s}: want laststep or name=<pca.pt>,<models.pt> (existing files)")
    return out


class PoseTap:
    """Pose read out during generation, no extra pass: hooks keep the target tokens of the forward at SIGMA (the 8-step
    schedule's last NFE), PCA-projected per head, and `save` decodes them with each head, one 81-frame window per
    attention window (each latent from the window centred on it, as long-form generation attends)."""

    def __init__(self, heads: dict[str, tuple[Path, Path]], device: str = "cuda") -> None:
        from train_native_readouts import PoseHead  # noqa: PLC0415

        self.heads = {}
        for name, (pca_path, models_path) in heads.items():
            pca = torch.load(pca_path, map_location=device, weights_only=False)
            w = (pca["v"] / pca["sd"][:, :, None]).float()
            head = PoseHead(w.shape[-1], len(pca["blocks"]), 8, 384, 4).to(device).eval()
            head.load_state_dict(torch.load(models_path, map_location=device, weights_only=False)["pose"])
            self.heads[name] = (list(pca["blocks"]), w, torch.einsum("ld,lde->le", pca["mu"].float(), w), head)
        self.blocks = sorted({b for blocks, *_ in self.heads.values() for b in blocks})
        self.shape, self.active, self.note = None, False, None
        self.buf: dict[str, dict[int, torch.Tensor]] = {}
        self.sigmas: list[float] = []
        logger.info(f"pose tap: heads {list(heads)}, blocks {self.blocks}, read at sigma {SIGMA}")

    def attach(self, pipe: object) -> None:
        build = pipe.stage._build_transformer

        def hooked(*a: object, **k: object) -> object:
            model = build(*a, **k)
            self.install(model)
            return model

        pipe.stage._build_transformer = hooked

    def start_clip(self, num_frames: int, res: int) -> None:
        self.num_frames, self.shape = num_frames, ((num_frames - 1) // 8 + 1, res // 32, res // 32)
        self.buf, self.sigmas, self.note, self.active = {}, [], None, False

    def install(self, x0_model: object) -> None:
        vm = x0_model.velocity_model
        if getattr(vm, "_pose_tap", False):
            return
        vm._pose_tap = True

        def pre(_m: object, args: tuple, kwargs: dict) -> None:
            video = kwargs.get("video", args[0] if args else None)
            sigma = float(video.sigma.flatten()[0])
            self.sigmas.append(sigma)
            self.active = self.shape is not None and abs(sigma - SIGMA) < 1e-4
            if self.active:
                n = math.prod(self.shape)
                t = video.positions[0, 0, :n, 0].float() if video.positions.shape[2] >= n else None
                rows = None if t is None else t.reshape(self.shape[0], -1)
                if rows is None or not bool((rows == rows[:, :1]).all() and (rows[1:, 0] > rows[:-1, 0]).all()):
                    self.note = f"target tokens not a full frame-major {self.shape} grid (token drop?): pose skipped"
                    self.active = False

        def grab(_m: object, _a: object, _k: object, out: tuple, i: int) -> None:
            if not self.active:
                return
            x = out[0].x[0, : math.prod(self.shape)].float()
            for name, (blocks, w, off, _h) in self.heads.items():
                if i in blocks:
                    j = blocks.index(i)
                    self.buf.setdefault(name, {})[i] = (x @ w[j] - off[j]).to(torch.bfloat16)

        vm.register_forward_pre_hook(pre, with_kwargs=True)
        for i in self.blocks:
            vm.transformer_blocks[i].register_forward_hook(
                lambda m, a, k, o, i=i: grab(m, a, k, o, i), with_kwargs=True
            )

    @torch.no_grad()
    def decode(self) -> dict | None:
        """{head: {key: [num_frames, ...] per frame, or per clip (betas, frame-weighted mean over windows)}}."""
        if self.note or not self.buf:
            logger.warning(self.note or f"pose tap: no forward at sigma {SIGMA} (forwards {self.sigmas})")
            return None
        n_lat, gh, gw = self.shape
        starts = head_starts(n_lat)
        out = {}
        for name, (blocks, _w, _off, head) in self.heads.items():
            x = torch.stack([self.buf[name][b] for b in blocks]).reshape(len(blocks), n_lat, gh, gw, -1).float()
            if (gh, gw) != (GRID, GRID):  # above 512 px (untrained input): mean-pool to the head's grid; its 2D stays in 512 px units
                if gh % GRID or gw % GRID:
                    raise ValueError(f"pose tap: {gh} x {gw} tokens do not pool to {GRID} x {GRID}")
                x = x.unflatten(3, (GRID, gw // GRID)).unflatten(2, (GRID, gh // GRID)).mean((3, 5))
            runs = {
                s: head(x[:, [0, *range(s, min(s + HEAD_WIN, n_lat))]][None])
                for s in sorted(set(starts.values()) or {1})
            }
            first = runs[min(runs)]
            res: dict[str, torch.Tensor] = {}
            for k, v in first.items():
                if k == "hand_verts":  # 778 vertices per hand per frame: recompute from hand_rot + hand_betas with MANO
                    continue
                if v.dim() > 1 and v.shape[1] == FRAMES:
                    parts = [v[0, :1]] + [runs[starts[lat]][k][0, 8 * (lat - starts[lat]) + 1 : 8 * (lat - starts[lat] + 1) + 1]
                                          for lat in range(1, n_lat)]  # fmt: skip
                    res[k] = torch.cat(parts)[: self.num_frames].cpu()
                else:
                    wts = [sum(1 for s in starts.values() if s == s0) or 1 for s0 in runs]
                    res[k] = (sum(wt * r[k][0] for wt, r in zip(wts, runs.values(), strict=True)) / sum(wts)).cpu()
            out[name] = res
        return out

    def save(self, path: Path, meta: dict | None = None) -> bool:
        pose = self.decode()
        self.buf, self.active = {}, False
        if pose is None:
            return False
        torch.save({"sigma": SIGMA, "forwards": self.sigmas, "num_frames": self.num_frames,
                    "head_windows": sorted(set(head_starts(self.shape[0]).values())), **(meta or {}), "pose": pose},
                   path)  # fmt: skip
        return True
