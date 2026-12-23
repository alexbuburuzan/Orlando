"""DiT block hidden states for readout probes, built through the keyframe strategy's fixed-eval path."""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from accelerate.utils import send_to_device
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from pydantic import TypeAdapter
from safetensors.torch import load_file
from torch import Tensor
from torch.utils.data import DataLoader, default_collate

from ltx_core.text_encoders.gemma import convert_to_additive_mask
from ltx_trainer import logger
from ltx_trainer.config import FixedEvalConfig, TrainingStrategyConfig, load_yaml_with_includes
from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.gpu_utils import free_gpu_memory
from ltx_trainer.model_loader import (
    embedding_weight_paths,
    load_embeddings_processor,
    load_text_encoder,
    load_transformer,
    read_video_scale_factors,
    resolve_video_vae_path,
)
from ltx_trainer.quantization import QuantizationOptions, quantize_model
from ltx_trainer.timestep_samplers import UniformTimestepSampler
from ltx_trainer.training_strategies import ModelInputs, get_training_strategy
from ltx_trainer.training_strategies.keyframe_conditioning import (
    FixedDraw,
    KeyframeConditioningConfig,
    KeyframeConditioningStrategy,
    fixed_eval_noise,
)

if TYPE_CHECKING:
    from ltx_core.text_encoders.gemma.tokenizer import LTXGemmaTokenizer

DEFAULT_CAPTION = (
    "[VISUAL]: A sign language interpreter stands forward-facing, centred against a plain studio backdrop, "
    "and signs continuously in British Sign Language with clear gestures, mouthing and a professional facial "
    "expression.\n[SPEECH]: None.\n[SOUNDS]: None.\n[TEXT]: None."
)


def repo_root() -> Path:
    """``LTX_ROOT`` if set, else the checkout this module lives in."""
    env = os.environ.get("LTX_ROOT")
    return Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[5]


def load_run_config(config_path: str | Path) -> dict[str, Any]:
    """Training YAML with its ``includes:`` resolved the way ``scripts/train.py`` does."""
    return load_yaml_with_includes(config_path, unsafe=True)


def resolve_path(path: str | Path, root: Path | None = None) -> Path:
    """Absolute paths that exist win; otherwise the path is taken relative to the repo root."""
    p = Path(path).expanduser()
    if p.is_absolute() and p.exists():
        return p
    return (root or repo_root()) / p


@dataclass
class ExtractedFeatures:
    """One batch's hooked hidden states; window tokens are ``(B, F', H', W', D)``."""

    names: list[str]
    sigma: float
    window: dict[int, Tensor]
    keyframe: dict[int, Tensor] = field(default_factory=dict)
    context: dict[str, Tensor] = field(default_factory=dict)  # caption-side taps, ``(B, L, D)``
    velocity: Tensor | None = None
    latent_shape: tuple[int, int, int] = (0, 0, 0)
    seconds: float = 0.0

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> ExtractedFeatures:
        conv = {"device": device, **({"dtype": dtype} if dtype is not None else {})}
        return ExtractedFeatures(
            names=self.names,
            sigma=self.sigma,
            window={k: v.to(**conv) for k, v in self.window.items()},
            keyframe={k: v.to(**conv) for k, v in self.keyframe.items()},
            context={k: v.to(**conv) for k, v in self.context.items()},
            velocity=None if self.velocity is None else self.velocity.to(**conv),
            latent_shape=self.latent_shape,
            seconds=self.seconds,
        )

    def cpu_fp16(self) -> ExtractedFeatures:
        return self.to("cpu", torch.float16)


class _StopForward(Exception):
    """Raised by the hook of the last read block so the forward ends there (readout efficiency: no blocks after it)."""


class _SkipBlock(torch.nn.Module):
    """Stands in for a pruned transformer block: passes ``(video, audio)`` through unchanged while ``active``."""

    def __init__(self, block: torch.nn.Module) -> None:
        super().__init__()
        self.block = block
        self.active = True

    def forward(self, video: Any = None, audio: Any = None) -> tuple[Any, Any]:
        if self.active:
            return video, audio
        return self.block(video=video, audio=audio)


def gather_tokens(x: Tensor, keep: Tensor, dim: int) -> Tensor:
    """Index ``x`` along its token axis ``dim`` with per-sample indices ``keep`` ``[B, K]``."""
    idx = keep.to(x.device)
    shape = [1] * x.ndim
    shape[0], shape[dim] = idx.shape[0], idx.shape[1]
    idx = idx.view(shape)
    expand = list(x.shape)
    expand[dim] = idx.shape[dim]
    return torch.gather(x, dim, idx.expand(expand))


def scatter_tokens(x: Tensor, keep: Tensor, total: int) -> Tensor:
    """Inverse of ``gather_tokens`` on ``[B, K, D]``: a ``[B, total, D]`` tensor, zeros where tokens were dropped."""
    out = torch.zeros(x.shape[0], total, x.shape[2], device=x.device, dtype=x.dtype)
    return out.scatter(1, keep.to(x.device).unsqueeze(-1).expand(-1, -1, x.shape[2]), x)


def token_offsets(tokenizer: LTXGemmaTokenizer, text: str) -> list[tuple[int, int]]:
    """Character span of each valid token, in order, as ``LTXGemmaTokenizer.tokenize_with_weights`` tokenizes it."""
    hf, max_length = tokenizer.tokenizer, tokenizer.max_length
    enc = hf(text.strip(), padding=False, truncation=True, max_length=max_length, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    if not ids or ids[0] != hf.bos_token_id:
        offsets = [(0, 0), *offsets][: tokenizer.max_length]
    return offsets


class _CaptionEmbeddings:
    """Pre-connector Gemma features of one caption, broadcast to a batch."""

    def __init__(self, feats: Tensor, mask: Tensor, text: str, offsets: list[tuple[int, int]] | None = None) -> None:
        self.feats = feats  # [L, D]
        self.mask = mask  # [L]
        self.text = text
        self.offsets = offsets  # character span of each valid token, in the connector's (right-padded) order

    def conditions(self, batch_size: int, device: torch.device) -> dict[str, Any]:
        return {
            "video_prompt_embeds": self.feats.to(device).unsqueeze(0).expand(batch_size, -1, -1),
            "prompt_attention_mask": self.mask.to(device).unsqueeze(0).expand(batch_size, -1),
            "prompt": [self.text] * batch_size,
        }

    def word_positions(self, start: int, end: int) -> list[int]:
        """Context positions of the tokens overlapping characters ``[start, end)`` (the connector right-pads)."""
        if self.offsets is None:
            raise ValueError("caption was encoded without token offsets")
        return [i for i, (s, e) in enumerate(self.offsets) if s < end and e > start and e > s]


class DiTFeatureExtractor:
    """Hooks ``transformer_blocks[i]`` outputs while forwarding clips exactly as the fixed eval does.

    ``taps`` picks what is read at each block: ``out`` the block output (keyed ``i``), ``q`` / ``k`` the video
    self-attention's queries / keys after their RMSNorm and before RoPE (keyed ``"<i>q"`` / ``"<i>k"``), i.e. the
    content half of the query-key matching that DiffTrack / DiTracker read correspondence from. Text cross-attention
    taps: ``xq`` the video tokens' queries after RMSNorm, ``xo`` the cross-attention output before its gate, both
    ``(B, T, D)`` in ``window``; ``xk`` the caption keys after RMSNorm, ``(B, L, D)`` in ``context``.
    ``active_taps`` narrows the capture per forward without re-registering hooks.

    The transformer loads lazily on the first forward, so ``encode_caption`` can borrow the GPU for Gemma first.
    """

    def __init__(
        self,
        config_path: str | Path | None,
        lora_path: str | Path | None = None,
        layers: Sequence[int] = (47,),
        quantization: QuantizationOptions | None = None,
        device: str | torch.device = "cuda",
        latent_root: str | Path | None = None,
        keep_velocity: bool = False,
        noise_seed: int | None = None,
        keyframe: bool = True,
        extra_lora_path: str | Path | None = None,
        taps: Sequence[str] = ("out",),
        stop_after: int | None = None,
        skip_blocks: Sequence[int] = (),
    ) -> None:
        self.device = torch.device(device)
        # Readout efficiency (opt-in): end the forward after block ``stop_after`` (no later blocks, no output head),
        # and replace ``skip_blocks`` by identities. Features at the read blocks are unchanged by ``stop_after``.
        self.stop_after = None if stop_after is None else int(stop_after)
        self.skip_blocks = tuple(sorted({int(i) for i in skip_blocks}))
        self._skips: dict[int, _SkipBlock] = {}
        if set(taps) - {"out", "q", "k", "xq", "xo", "xk"}:
            raise ValueError(f"unknown taps {taps}")
        self.taps = tuple(taps)
        self.active_taps: set[str] = set(self.taps)
        self.extra_lora_path = None if extra_lora_path is None else Path(extra_lora_path)
        self.layers = tuple(sorted({int(i) for i in layers}))
        self.quantization = quantization
        self.lora_path = None if lora_path is None else Path(lora_path)
        self.keep_velocity = keep_velocity
        self.keyframe = keyframe  # False: no appended keyframe and no clean frame-0 hold (pure text-to-video path)
        self.latent_root = None if latent_root is None else Path(latent_root).expanduser()
        self.caption: _CaptionEmbeddings | None = None
        self.transformer: torch.nn.Module | None = None
        self.embeddings_processor: torch.nn.Module | None = None
        self.last_inputs: ModelInputs | None = None
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._captured: dict[int | str, Tensor] = {}
        self._sampler = UniformTimestepSampler()

        self.config: dict[str, Any] = {} if config_path is None else load_run_config(config_path)
        if noise_seed is None:  # the run's own fixed-eval seed, so the noise matches its fixed eval
            noise_seed = (self.config.get("fixed_eval") or {}).get("seed", FixedEvalConfig().seed)
        self.noise_seed = noise_seed
        self.model_paths = {
            k: resolve_path(v) for k, v in self.config.get("model", {}).items() if k.endswith("_path") and v
        }
        if os.environ.get("READOUT_MODEL_PATH"):  # another base under the run's LoRA, e.g. the distilled transformer
            self.model_paths["model_path"] = resolve_path(os.environ["READOUT_MODEL_PATH"])
        if "data" in self.config and self.latent_root is None:
            self.latent_root = resolve_path(self.config["data"]["preprocessed_data_root"])
        self.strategy: KeyframeConditioningStrategy | None = None
        if "training_strategy" in self.config:
            self.strategy = self._build_strategy(self.config["training_strategy"])
            if not self.keyframe:
                self._drop_keyframe(self.strategy)

    # ------------------------------------------------------------------ construction
    @staticmethod
    def _drop_keyframe(strategy: KeyframeConditioningStrategy) -> None:
        """Treat every row as text-only: nothing appended, frame 0 left noisy (2026-09-21 no-keyframe readout)."""
        strategy._text_only_rows = lambda _latents, batch_size, device: torch.ones(
            batch_size, dtype=torch.bool, device=device
        )

    @staticmethod
    def _build_strategy(raw: dict[str, Any]) -> KeyframeConditioningStrategy:
        # Readout draws are fixed: no cross-clip, no dropout, no references, whatever the run used.
        raw = {**raw, "cross_clip_cond_p": 0.0, "cond_dropout_p": 0.0, "in_context": None, "text_only_sources": [],
               "keyframe_outside_only": False, "caption_shift_p": 0.0, "bg_drop": None}  # every token, no shift
        cfg = TypeAdapter(TrainingStrategyConfig).validate_python(raw)
        if not isinstance(cfg, KeyframeConditioningConfig):
            raise ValueError(f"readout needs the keyframe_conditioning strategy, got {cfg.name}")
        strategy = get_training_strategy(cfg)
        assert isinstance(strategy, KeyframeConditioningStrategy)
        return strategy

    @classmethod
    def from_modules(
        cls,
        transformer: torch.nn.Module,
        embeddings_processor: torch.nn.Module,
        strategy: KeyframeConditioningStrategy,
        layers: Sequence[int],
        device: str | torch.device = "cpu",
        keep_velocity: bool = False,
        keyframe: bool = True,
    ) -> DiTFeatureExtractor:
        """Wrap already-built modules (tests, custom loaders)."""
        self = cls(None, layers=layers, device=device, keep_velocity=keep_velocity, keyframe=keyframe)
        self.strategy = strategy
        if not self.keyframe:
            self._drop_keyframe(strategy)
        self.embeddings_processor = embeddings_processor
        self.transformer = transformer.to(self.device).eval()
        self._apply_skips()
        self._register_hooks()
        return self

    def _ensure_loaded(self) -> None:
        if self.transformer is not None:
            return
        if self.strategy is None:
            raise RuntimeError("no training_strategy in the config")
        model_path = self.model_paths["model_path"]
        self.strategy.video_scale_factors = read_video_scale_factors(
            resolve_video_vae_path(model_path, self.model_paths.get("video_vae_path"))
        )
        lean = getattr(self, "lean", False)  # build on CPU; only the blocks that run go to the GPU (16 GB cards)
        logger.info(f"Loading transformer {model_path} onto {'cpu' if lean else self.device}")
        transformer = load_transformer(model_path, device="cpu" if lean else self.device, dtype=torch.bfloat16)
        self.embeddings_processor = load_embeddings_processor(
            embedding_weight_paths(model_path, self.model_paths["text_encoder_path"]),
            gemma_model_path=self.model_paths["text_encoder_path"],
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.embeddings_processor.feature_extractor = None
        self.embeddings_processor.audio_connector = None
        from ltx_trainer.trainer import LtxvTrainer  # noqa: PLC0415

        LtxvTrainer._strip_audio_branch(transformer)
        if self.quantization is not None:
            logger.info(f"Quantizing the base with {self.quantization}")
            transformer = quantize_model(transformer, precision=self.quantization)
        transformer.requires_grad_(False)
        if self.lora_path is not None:
            transformer = self._attach_lora(transformer, self.lora_path)
        if self.extra_lora_path is not None:
            self._attach_extra_lora(transformer, self.extra_lora_path)
        self.transformer = transformer.eval()
        self._apply_skips()
        if lean:
            self._move_used(self.device)
        self._register_hooks()

    def _move_used(self, device: torch.device) -> None:
        """Move everything but the skipped blocks and those after ``stop_after`` (never run) to ``device``."""
        model, blocks = self.model, self.model.transformer_blocks
        unused = set(self.skip_blocks) | ({i for i in range(len(blocks)) if i > self.stop_after} if self.stop_after is not None else set())
        for name, child in model.named_children():
            if name != "transformer_blocks":
                child.to(device)
        for name, p in list(model.named_parameters(recurse=False)):
            p.data = p.data.to(device)
        for name, b in list(model.named_buffers(recurse=False)):
            setattr(model, name, b.to(device))
        for i, b in enumerate(blocks):
            if i not in unused:
                b.to(device)
        logger.info(f"lean load: {len(blocks) - len(unused)} of {len(blocks)} blocks on {device}")

    def _apply_skips(self) -> None:
        blocks = self.model.transformer_blocks
        for i in self.skip_blocks:
            if i >= len(blocks):
                raise ValueError(f"skip block {i} out of range for {len(blocks)} blocks")
            if i in self.layers or (self.stop_after is not None and i == self.stop_after):
                raise ValueError(f"block {i} is read, it cannot be skipped")
            if not isinstance(blocks[i], _SkipBlock):
                self._skips[i] = _SkipBlock(blocks[i])
                blocks[i] = self._skips[i]
        if self.skip_blocks:
            logger.info(f"skipping blocks {list(self.skip_blocks)}")

    def set_skips_active(self, active: bool) -> None:
        """Toggle the pruned blocks (e.g. prune the student only while the teacher runs the full depth)."""
        for m in self._skips.values():
            m.active = active

    def _attach_lora(self, transformer: torch.nn.Module, lora_path: Path) -> torch.nn.Module:
        state_dict = {k.replace("diffusion_model.", "", 1): v for k, v in load_file(lora_path).items()}
        lora_cfg = self.config.get("lora") or {}
        rank = int(lora_cfg.get("rank") or next(v.shape[0] for k, v in state_dict.items() if "lora_A" in k))
        alpha = int(lora_cfg.get("alpha") or rank)
        targets = lora_cfg.get("target_modules") or sorted(
            {k.split(".lora_")[0].split(".")[-1] for k in state_dict if ".lora_" in k}
        )
        if not lora_cfg:
            logger.warning(f"no lora block in the config: rank {rank}, alpha {alpha}, targets {targets} inferred")
        has_mag = any("lora_magnitude_vector" in k for k in state_dict)
        use_dora = bool(lora_cfg.get("use_dora")) or has_mag
        if use_dora and not has_mag:  # the trainer re-inits magnitudes for a plain checkpoint; not supported here
            raise RuntimeError(f"{lora_path.name}: config says DoRA but the checkpoint has no magnitude vectors")
        if use_dora:
            from ltx_trainer.dora_fast import patch_peft_dora_fast  # noqa: PLC0415

            patch_peft_dora_fast()  # the trainer's DoRA forward, incl. the int8-quanto dequantize
        peft_model = get_peft_model(
            transformer,
            LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0, use_dora=use_dora),
        )
        result = set_peft_model_state_dict(peft_model.get_base_model(), state_dict)
        unexpected = getattr(result, "unexpected_keys", [])
        missing = [k for k in (getattr(result, "missing_keys", []) or []) if "lora_" in k]
        if unexpected or missing:
            raise RuntimeError(
                f"{lora_path.name}: {len(unexpected)} unexpected (e.g. {unexpected[:3]}), "
                f"{len(missing)} adapter weights missing (e.g. {missing[:3]})"
            )
        kind = "DoRA" if use_dora else "LoRA"
        logger.info(f"{kind} {lora_path.name} attached (rank {rank}, alpha {alpha}, {len(state_dict)} tensors)")
        return peft_model

    def _attach_extra_lora(self, peft_model: torch.nn.Module, path: Path) -> None:
        """A second adapter (e.g. the CleanDIFT LoRA) stacked on the first; both stay active, frozen."""
        from safetensors import safe_open  # noqa: PLC0415

        with safe_open(path, "pt") as f:
            meta = f.metadata() or {}
            self.extra_lora_meta = dict(meta)
            state_dict = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 (safe_open is not a dict)
        rank = int(meta.get("rank") or next(v.shape[0] for k, v in state_dict.items() if "lora_A" in k))
        alpha = int(meta.get("alpha") or rank)
        targets = (
            meta["targets"].split(",")
            if meta.get("targets")
            else sorted({k.split(".lora_")[0].split(".")[-1] for k in state_dict if ".lora_" in k})
        )
        peft_model.add_adapter("extra", LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0))
        result = set_peft_model_state_dict(peft_model, state_dict, adapter_name="extra")
        unexpected = getattr(result, "unexpected_keys", [])
        if unexpected:
            raise RuntimeError(f"{len(unexpected)} extra-LoRA tensors did not match, e.g. {unexpected[:3]}")
        peft_model.base_model.set_adapter(["default", "extra"], inference_mode=True)
        logger.info(f"extra LoRA {path.name} attached (rank {rank}, alpha {alpha}); active adapters: default+extra")

    @property
    def model(self) -> torch.nn.Module:
        """The underlying ``LTXModel`` (through the PEFT wrapper when a LoRA is attached)."""
        t = self.transformer
        return t.get_base_model() if hasattr(t, "get_base_model") else t

    def _register_hooks(self) -> None:
        blocks = self.model.transformer_blocks
        for i in self.layers:
            if i >= len(blocks):
                raise ValueError(f"layer {i} out of range for {len(blocks)} blocks")

            def hook(_module: torch.nn.Module, _args: object, _kwargs: object, output: tuple, idx: int = i) -> None:
                if "out" in self.active_taps:
                    self._captured[idx] = output[0].x.detach().clone()

            def tap_hook(_module: torch.nn.Module, _args: object, output: Tensor, key: str, tap: str) -> None:
                if tap in self.active_taps:
                    self._captured[key] = output.detach().clone()

            if "out" in self.taps:
                self._hooks.append(blocks[i].register_forward_hook(hook, with_kwargs=True))
            block = blocks[i].block if isinstance(blocks[i], _SkipBlock) else blocks[i]
            modules = {
                "q": block.attn1.q_norm, "k": block.attn1.k_norm,
                "xq": block.attn2.q_norm, "xk": block.attn2.k_norm, "xo": block.attn2,
            }  # fmt: skip
            for tap, module in modules.items():
                if tap in self.taps:
                    fn = functools.partial(tap_hook, key=f"{i}{tap}", tap=tap)
                    self._hooks.append(module.register_forward_hook(fn))
        if self.stop_after is not None:
            if self.stop_after < max(self.layers):
                raise ValueError(f"stop_after {self.stop_after} is before the last read block {max(self.layers)}")

            def stop_hook(_module: torch.nn.Module, _args: object, _kwargs: object, _output: object) -> None:
                raise _StopForward

            # Registered after the capture hooks of the same block, so they run first.
            self._hooks.append(blocks[self.stop_after].register_forward_hook(stop_hook, with_kwargs=True))

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ------------------------------------------------------------------ captions
    def encode_caption(self, text: str = DEFAULT_CAPTION, cache: str | Path | None = None) -> None:
        """Gemma-encode one caption (pre-connector features, as ``conditions/`` stores them) for every clip."""
        if cache is not None and Path(cache).is_file():
            data = torch.load(cache, map_location="cpu", weights_only=True)
            if data["prompt"] == text:
                self.caption = _CaptionEmbeddings(data["video_prompt_embeds"], data["prompt_attention_mask"], text)
                return
        self.caption = self.encode_captions([text])[0]
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"video_prompt_embeds": self.caption.feats, "prompt_attention_mask": self.caption.mask, "prompt": text},
                cache,
            )

    def encode_captions(self, texts: Sequence[str], batch_size: int = 8) -> list[_CaptionEmbeddings]:
        """Gemma-encode captions with one model load; each carries its tokens' character offsets."""
        text_encoder_path = self.model_paths["text_encoder_path"]
        processor = load_embeddings_processor(
            embedding_weight_paths(self.model_paths["model_path"], text_encoder_path),
            gemma_model_path=text_encoder_path,
            device="cpu",
            dtype=torch.bfloat16,
        )
        feature_extractor = processor.feature_extractor.to(self.device)
        del processor
        text_encoder = load_text_encoder(text_encoder_path, device=self.device, dtype=torch.bfloat16)
        out = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                for text, (hidden, mask) in zip(chunk, text_encoder.encode(chunk), strict=True):
                    feats, _ = feature_extractor(hidden, mask, "left")
                    offsets = token_offsets(text_encoder.tokenizer, text)
                    out.append(
                        _CaptionEmbeddings(feats[0].cpu().contiguous(), mask[0].cpu().contiguous(), text, offsets)
                    )
        del text_encoder, feature_extractor
        free_gpu_memory()
        return out

    def use_disk_captions(self) -> None:
        """Condition on each clip's own ``conditions/`` file instead of the generic caption."""
        self.caption = None

    # ------------------------------------------------------------------ data
    def dataset(self, clip_list: str | Path | Sequence[str] | None = None) -> PrecomputedDataset:
        if self.latent_root is None:
            raise RuntimeError("latent_root is not set")
        sources = ["latents"] if self.caption is not None else ["latents", "conditions"]
        return PrecomputedDataset(str(self.latent_root), data_sources=sources, clip_list=clip_list)

    # ------------------------------------------------------------------ forward
    def _conditions(self, batch: dict[str, Any], batch_size: int) -> dict[str, Any]:
        if self.caption is not None:
            conditions = self.caption.conditions(batch_size, self.device)
        else:
            conditions = dict(batch["conditions"])
        video_features = conditions["video_prompt_embeds"]
        additive_mask = convert_to_additive_mask(conditions["prompt_attention_mask"], video_features.dtype)
        video_embeds, audio_embeds, attention_mask = self.embeddings_processor.create_embeddings(
            video_features, None, additive_mask
        )
        conditions["video_prompt_embeds"] = video_embeds
        conditions["audio_prompt_embeds"] = audio_embeds
        conditions["prompt_attention_mask"] = attention_mask
        return conditions

    @torch.inference_mode()
    def extract(
        self,
        batch: dict[str, Any],
        sigma: float,
        names: Sequence[str] | None = None,
        cond_sigma: float | None = None,
        token_keep: Tensor | None = None,
    ) -> ExtractedFeatures:
        """Forward one collated batch at ``sigma`` (fixed-eval draws) and return the hooked block outputs.

        ``cond_sigma`` replaces the timestep conditioning without changing the noise level: a CleanDIFT student fed
        clean latents (``sigma`` 0) with its learned conditioning sigma. ``token_keep`` ``[B, K]`` (long) forwards
        only those window tokens (RoPE positions kept); the returned features hold zeros at the dropped tokens."""
        self._ensure_loaded()
        batch = send_to_device(batch, self.device)
        latents = batch["latents"]["latents"]
        batch_size = latents.shape[0]
        names = list(names) if names is not None else [str(int(i)) for i in batch["idx"]]
        noise = fixed_eval_noise(names, tuple(latents.shape[1:]), self.noise_seed)
        fixed = FixedDraw(sigma=torch.full((batch_size,), float(sigma)), noise=noise, cond_idx=0)
        batch = {**batch, "conditions": self._conditions(batch, batch_size)}
        inputs = self.strategy.prepare_training_inputs(batch, self._sampler, fixed=fixed)
        if cond_sigma is not None:
            inputs.video = dataclasses.replace(
                inputs.video,
                timesteps=torch.full_like(inputs.video.timesteps, float(cond_sigma)),
                sigma=torch.full_like(inputs.video.sigma, float(cond_sigma)),
            )
        if token_keep is not None:
            if self.keyframe:
                raise ValueError("token_keep needs keyframe=False (window tokens only)")
            v = inputs.video
            inputs.video = dataclasses.replace(
                v,
                latent=gather_tokens(v.latent, token_keep, 1),
                timesteps=gather_tokens(v.timesteps, token_keep, 1),
                positions=gather_tokens(v.positions, token_keep, 2),
                keyframes_mask=None if v.keyframes_mask is None else gather_tokens(v.keyframes_mask, token_keep, 1),
            )
        self.last_inputs = inputs

        frames = int(batch["latents"]["num_frames"][0])
        height = int(batch["latents"]["height"][0])
        width = int(batch["latents"]["width"][0])
        seq = frames * height * width
        hw = height * width
        total = inputs.video.latent.shape[1] if token_keep is None else token_keep.shape[1]
        expected = seq + (hw if self.keyframe else 0)
        if token_keep is not None:
            expected = token_keep.shape[1]
        if total != expected:
            raise RuntimeError(f"expected {seq} window + {expected - seq} keyframe tokens, got {total}")

        self._captured.clear()
        start = torch.cuda.Event(enable_timing=True) if self.device.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if start is not None else None
        if start is not None:
            start.record()
        # bf16 autocast, as Accelerate's mixed precision does in training (latents arrive in fp32).
        video_pred = None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            try:
                video_pred, _ = self.transformer(video=inputs.video, audio=None, perturbations=None)
            except _StopForward:
                pass  # early exit after the last read block; no velocity
        seconds = 0.0
        if start is not None:
            end.record()
            torch.cuda.synchronize(self.device)
            seconds = start.elapsed_time(end) / 1000.0

        context = {k: x for k, x in self._captured.items() if str(k).endswith("xk")}
        captured = {k: x for k, x in self._captured.items() if k not in context}
        if token_keep is not None:
            captured = {i: scatter_tokens(x, token_keep, seq) for i, x in captured.items()}
        window = {i: x[:, :seq].reshape(batch_size, frames, height, width, -1) for i, x in captured.items()}
        keyframe = {}
        if self.keyframe:
            keyframe = {i: x[:, seq:].reshape(batch_size, height, width, -1) for i, x in captured.items()}
        self._captured.clear()
        return ExtractedFeatures(
            names=names,
            sigma=float(sigma),
            window=window,
            keyframe=keyframe,
            context=context,
            velocity=(
                video_pred[:, :seq].reshape(batch_size, frames, height, width, -1)
                if self.keep_velocity and video_pred is not None
                else None
            ),
            latent_shape=(frames, height, width),
            seconds=seconds,
        )

    def iter_clips(
        self,
        clip_list: str | Path | Sequence[str] | None,
        sigmas: Sequence[float],
        batch_size: int = 1,
        num_workers: int = 2,
        limit: int | None = None,
        cond_sigma: float | None = None,
    ) -> Iterator[ExtractedFeatures]:
        """Yield features for every clip of the list, one batch per sigma (clip order is the dataset's)."""
        dataset = self.dataset(clip_list)
        indices = list(range(len(dataset)))[:limit]
        loader = DataLoader(
            torch.utils.data.Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=default_collate,
            pin_memory=self.device.type == "cuda",
        )
        for batch in loader:
            names = [dataset.rel_path(int(i)) for i in batch["idx"]]
            for sigma in sigmas:
                yield self.extract(batch, sigma, names, cond_sigma=cond_sigma)
