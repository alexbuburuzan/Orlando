# Modified for Orlando from LTX-2.x (Lightricks, https://github.com/Lightricks/LTX-2); see LICENSE.md, Section 3.
import contextlib
import json
import math
import os
import re
import subprocess
import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import torch
import wandb
import yaml
from accelerate import Accelerator, DistributedType
from accelerate.utils import (
    DistributedDataParallelKwargs,
    GradientAccumulationPlugin,
    InitProcessGroupKwargs,
    broadcast,
    gather_object,
    send_to_device,
    set_seed,
)
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import ModulesToSaveWrapper
from pydantic import BaseModel
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    LRScheduler,
    PolynomialLR,
    SequentialLR,
    StepLR,
)
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
from torch.utils.data._utils import signal_handling

from ltx_core.text_encoders.gemma import convert_to_additive_mask
from ltx_trainer import logger
from ltx_trainer.config import LtxTrainerConfig
from ltx_trainer.config_display import print_config
from ltx_trainer.datasets import (
    InContextBatchSampler,
    PrecomputedDataset,
    SafeItems,
    SourceHomogeneousBatchSampler,
    collate_safe,
)
from ltx_trainer.gpu_utils import free_gpu_memory, get_gpu_memory_gb
from ltx_trainer.hf_hub_utils import push_to_hub
from ltx_trainer.model_loader import (
    embedding_weight_paths,
    load_embeddings_processor,
    load_transformer,
    read_video_scale_factors,
    resolve_video_vae_path,
)
from ltx_trainer.progress import TrainingProgress
from ltx_trainer.quantization import quantize_model
from ltx_trainer.sigma_tracker import SigmaBucketTracker
from ltx_trainer.timestep_samplers import SAMPLERS
from ltx_trainer.training_state import ConfigFingerprint, RngStates, TrainingState
from ltx_trainer.training_strategies import ModelInputs, get_training_strategy
from ltx_trainer.training_strategies.keyframe_conditioning import (
    FixedDraw,
    KeyframeConditioningStrategy,
    fixed_eval_noise,
)
from ltx_trainer.validation_runner import ValidationRunner

# Disable irrelevant warnings from transformers
os.environ["TOKENIZERS_PARALLELISM"] = "true"

# Silence bitsandbytes warnings about casting
warnings.filterwarnings(
    "ignore", message="MatMul8bitLt: inputs will be cast from torch.bfloat16 to float16 during quantization"
)

# Disable progress bars if not main process
IS_MAIN_PROCESS = os.environ.get("LOCAL_RANK", "0") == "0"
if not IS_MAIN_PROCESS:
    from transformers.utils.logging import disable_progress_bar

    disable_progress_bar()

StepCallback = Callable[[int, int, list[Path]], None]  # (step, total, list[sampled_video_path]) -> None

MEMORY_CHECK_INTERVAL = 200
MAX_CONSECUTIVE_SKIPS = 50  # updates in a row with a non-finite gradient norm before the run stops
MAX_EMPTY_BATCHES = 50  # batches in a row with no usable clip before the run stops (the data itself is broken)
MAX_LOADER_FAILURES = 3  # DataLoader failures in a row, each followed by a rebuild, before the run stops
# Re-read the Slurm end time this often (an admin may move it).
DEADLINE_REFRESH_STEPS = int(os.environ.get("LTX_DEADLINE_REFRESH_STEPS", "200"))
# Smoke tests only: comma-separated optimization steps whose loss is made NaN, to exercise the non-finite guard.
DEBUG_NAN_STEPS = {int(x) for x in os.environ.get("LTX_DEBUG_NAN_STEPS", "").split(",") if x.strip()}


def _step_of(path: Path) -> int:
    """The step in a ``*step_NNNNN.*`` checkpoint name, -1 if none."""
    match = re.search(r"step_(\d+)", path.name)
    return int(match.group(1)) if match else -1


class TrainingStats(BaseModel):
    """Statistics collected during training"""

    total_time_seconds: float
    steps_per_second: float
    samples_per_second: float
    peak_gpu_memory_gb: float
    global_batch_size: int
    num_processes: int


@dataclass(frozen=True)
class TrainingStepOutput:
    """Output from a single training step."""

    loss: Tensor  # [B,] per-element loss (unreduced)
    sigma: Tensor  # [B,] sampled sigma, detached from computational graph


class LtxvTrainer:
    def __init__(self, trainer_config: LtxTrainerConfig) -> None:
        self._config = trainer_config
        # Stamp output_dir with a per-launch timestamp so each run is preserved, not overwritten.
        self._config.output_dir = str(Path(trainer_config.output_dir) / f"run_{datetime.now():%Y%m%d-%H%M%S}")  # noqa: DTZ005
        if IS_MAIN_PROCESS:
            print_config(trainer_config)
        self._training_strategy = get_training_strategy(self._config.training_strategy)
        # The VAE isn't loaded during training (latents are precomputed), so source the
        # video compression factors from the checkpoint's embedded VAE config. This keeps
        # the RoPE positions consistent with the VAE that produced the latents (and with
        # inference), instead of assuming the default 32x32x8 layout.
        self._training_strategy.video_scale_factors = read_video_scale_factors(
            resolve_video_vae_path(self._config.model.model_path, self._config.model.video_vae_path)
        )

        # ValidationRunner loads its own models (text encoder, VAE encoder/decoder, etc.),
        # caches prompt embeddings and conditioning media, then unloads encoders.
        self._validation_runner = ValidationRunner(
            config=self._config.validation,
            model_path=self._config.model.model_path,
            text_encoder_path=self._config.model.text_encoder_path,
            video_vae_path=self._config.model.video_vae_path,
            audio_vae_path=self._config.model.audio_vae_path,
            load_text_encoder_in_8bit=self._config.acceleration.load_text_encoder_in_8bit,
        )

        self._load_models()
        self._setup_accelerator()
        self._collect_trainable_params()
        self._loaded_checkpoint_path: Path | None = None
        self._load_checkpoint()
        self._prepare_models_for_training()
        self._dataset = None
        self._global_step = -1
        self._checkpoint_paths: list[Path] = []
        self._training_state_paths: list[Path] = []
        self._adopt_resumed_checkpoints()
        self._training_state_size_warned = False
        self._sigma_tracker = SigmaBucketTracker()
        self._wandb_run = None

    def train(  # noqa: PLR0912, PLR0915
        self,
        disable_progress_bars: bool = False,
        step_callback: StepCallback | None = None,
    ) -> tuple[Path, TrainingStats]:
        """
        Start the training process.
        Args:
            disable_progress_bars: Disable Rich progress bars (useful for multi-process runs).
            step_callback: Optional callback invoked after each optimization step.
        Returns:
            Tuple of (saved_model_path, training_stats)
        """
        device = self._accelerator.device
        cfg = self._config
        start_mem = get_gpu_memory_gb(device)

        train_start_time = time.time()

        initial_step, training_state = self._resume_state
        resuming = training_state is not None

        # Per rank and per resume step: ranks draw different noise/sigmas, and a chained job does not replay job 1's stream.
        set_seed(cfg.seed + initial_step, device_specific=True)
        logger.debug(f"Process {self._accelerator.process_index} using seed: {cfg.seed + initial_step} (+ rank)")

        self._init_optimizer()

        if training_state is not None and not self._restore_training_state(training_state):
            initial_step = 0
            resuming = False

        # Initialize W&B after restore so we only resume the run when state restore succeeds.
        resume_run_id = training_state.wandb_run_id if resuming and training_state is not None else None
        self._init_wandb(resume_run_id=resume_run_id)

        self._init_dataloader(resume_step=initial_step if resuming else 0)
        self._data_iter = iter(self._dataloader)
        self._init_timestep_sampler()
        self._init_fixed_eval()

        # Synchronize all processes after initialization
        self._accelerator.wait_for_everyone()

        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

        # Save the training configuration as YAML
        self._save_config()

        remaining_steps = cfg.optimization.steps - initial_step
        if remaining_steps <= 0:
            raise ValueError(
                f"No remaining training steps: initial_step={initial_step} >= "
                f"target_steps={cfg.optimization.steps}. Nothing to train."
            )

        if resuming:
            logger.info(f"🚀 Resuming training from step {initial_step} → {cfg.optimization.steps}")
        else:
            logger.info("🚀 Starting training...")

        # Create progress tracking (disabled for non-main processes or when explicitly disabled)
        progress_enabled = IS_MAIN_PROCESS and not disable_progress_bars
        progress = TrainingProgress(
            enabled=progress_enabled,
            total_steps=remaining_steps,
        )

        if IS_MAIN_PROCESS and disable_progress_bars:
            logger.warning("Progress bars disabled. Intermediate status messages will be logged instead.")

        self._transformer.train()
        self._global_step = initial_step

        peak_mem_during_training = start_mem

        sampled_videos_paths = None
        deadline = self._slurm_deadline()

        with progress:
            if cfg.validation.interval and not cfg.validation.skip_initial_validation:
                with self._offloaded_optimizer_state():
                    sampled_videos_paths = self._run_validation(progress)

            if self._fixed_eval is not None and cfg.fixed_eval.run_initial:
                self._run_fixed_eval()

            self._accelerator.wait_for_everyone()

            skipped_updates, consecutive_skips = 0, 0
            for step in range(remaining_steps * cfg.optimization.gradient_accumulation_steps):
                batch = self._next_batch()

                step_start_time = time.time()
                # The optimisation step this micro-batch belongs to (all micro-batches of one update share it; the
                # sync flag only flips on the last one), for per-step draws such as bg_drop.full_frame_p.
                self._training_strategy.opt_step = initial_step + step // cfg.optimization.gradient_accumulation_steps
                with self._accelerator.accumulate(self._transformer):
                    is_optimization_step = self._accelerator.sync_gradients
                    if is_optimization_step:
                        self._global_step += 1

                    output = self._training_step(batch)
                    # Always backward (DDP expects one after every synced forward); a NaN/inf loss on any rank reaches
                    # every rank's all-reduced gradients and shows up in the norm below.
                    loss = output.loss.mean()
                    if self._global_step in DEBUG_NAN_STEPS:  # test hook for the guard below
                        loss = loss * float("nan")
                    self._accelerator.backward(loss)

                    skip_update = False
                    if self._accelerator.sync_gradients and cfg.optimization.max_grad_norm > 0:
                        grad_norm = self._accelerator.clip_grad_norm_(
                            self._trainable_params,
                            cfg.optimization.max_grad_norm,
                        )
                        # Gradients are all-reduced by now, so the norm (and this decision) is the same on every rank.
                        skip_update = grad_norm is not None and not bool(torch.isfinite(torch.as_tensor(grad_norm)))

                    if skip_update:
                        skipped_updates += 1
                        consecutive_skips += 1
                        logger.warning(
                            f"⚠️ Non-finite loss or gradient norm: update {self._global_step} skipped "
                            f"({skipped_updates} so far, {consecutive_skips} in a row)"
                        )
                        if consecutive_skips >= MAX_CONSECUTIVE_SKIPS:
                            raise RuntimeError(
                                f"{consecutive_skips} updates in a row had a non-finite loss or gradient norm; "
                                "stopping (the last checkpoint holds finite weights)"
                            )
                    else:
                        if self._accelerator.sync_gradients:
                            consecutive_skips = 0
                        self._optimizer.step()
                    self._optimizer.zero_grad()

                    if self._lr_scheduler is not None:
                        self._lr_scheduler.step()

                    # Run validation if needed (handles DDP/FSDP work distribution internally)
                    if (
                        cfg.validation.interval
                        and self._global_step > 0
                        and self._global_step % cfg.validation.interval == 0
                        and is_optimization_step
                    ):
                        with self._offloaded_optimizer_state():
                            sampled_videos_paths = self._run_validation(progress)

                    # Save checkpoint if needed
                    if (
                        cfg.checkpoints.interval
                        and self._global_step > 0
                        and self._global_step % cfg.checkpoints.interval == 0
                        and is_optimization_step
                    ):
                        self._save_checkpoint()

                    if (
                        self._fixed_eval is not None
                        and self._global_step > 0
                        and self._global_step % cfg.fixed_eval.interval == 0
                        and is_optimization_step
                    ):
                        self._run_fixed_eval()

                    self._accelerator.wait_for_everyone()

                    # Call step callback if provided
                    if step_callback and is_optimization_step:
                        step_callback(self._global_step, cfg.optimization.steps, sampled_videos_paths)

                    self._accelerator.wait_for_everyone()

                    # Update progress and log metrics
                    current_lr = self._optimizer.param_groups[0]["lr"]
                    step_time = (time.time() - step_start_time) * cfg.optimization.gradient_accumulation_steps
                    step_loss = output.loss.detach().mean().item()

                    progress.update_training(
                        loss=step_loss,
                        lr=current_lr,
                        step_time=step_time,
                        advance=is_optimization_step,
                    )

                    # Log metrics to W&B (only on main process and optimization steps)
                    if IS_MAIN_PROCESS and is_optimization_step:
                        # Track per-element loss by sigma bucket
                        self._sigma_tracker.update(output.sigma.cpu().tolist(), output.loss.detach().cpu().tolist())
                        metrics = {
                            "train/loss": step_loss,
                            "train/learning_rate": current_lr,
                            "train/step_time": step_time,
                            "train/global_step": self._global_step,
                        }
                        metrics.update(self._sigma_tracker.get_metrics())
                        self._log_metrics(metrics)

                    # Fallback logging when progress bars are disabled
                    if disable_progress_bars and IS_MAIN_PROCESS and self._global_step % 20 == 0:
                        elapsed = time.time() - train_start_time
                        steps_done = self._global_step - initial_step
                        if steps_done > 0:
                            eta_seconds = elapsed / steps_done * (remaining_steps - steps_done)
                            eta = f"{eta_seconds // 3600:.0f}h {(eta_seconds % 3600) // 60:.0f}m"
                        else:
                            eta = "calculating..."
                        logger.info(
                            f"Step {self._global_step}/{cfg.optimization.steps} - "
                            f"Loss: {step_loss:.4f}, LR: {current_lr:.2e}, "
                            f"Time/Step: {step_time:.2f}s, ETA: {eta}, "
                            f"Time: {datetime.now():%Y-%m-%d %H:%M:%S}",  # noqa: DTZ005
                        )

                    # Sample GPU memory periodically
                    if step % MEMORY_CHECK_INTERVAL == 0:
                        current_mem = get_gpu_memory_gb(device)
                        peak_mem_during_training = max(peak_mem_during_training, current_mem)

                if is_optimization_step and self._global_step % DEADLINE_REFRESH_STEPS == 0:
                    deadline = self._slurm_deadline(previous=deadline)  # an admin may move the limit mid-job
                if is_optimization_step and self._past_deadline(deadline):
                    logger.info(f"⏱️ Slurm time limit near: stopping at step {self._global_step}, a chained job resumes")
                    break

        # Collect final stats
        train_end_time = time.time()
        end_mem = get_gpu_memory_gb(device)
        peak_mem = max(start_mem, end_mem, peak_mem_during_training)

        # Calculate steps/second over entire training
        total_time_seconds = train_end_time - train_start_time
        steps_per_second = (self._global_step - initial_step) / total_time_seconds

        samples_per_second = steps_per_second * self._accelerator.num_processes * cfg.optimization.batch_size

        stats = TrainingStats(
            total_time_seconds=total_time_seconds,
            steps_per_second=steps_per_second,
            samples_per_second=samples_per_second,
            peak_gpu_memory_gb=peak_mem,
            num_processes=self._accelerator.num_processes,
            global_batch_size=cfg.optimization.batch_size * self._accelerator.num_processes,
        )

        saved_path = self._save_checkpoint()

        if IS_MAIN_PROCESS:
            # Log the training statistics
            self._log_training_stats(stats)

            # Upload artifacts to hub if enabled
            if cfg.hub.push_to_hub:
                push_to_hub(saved_path, sampled_videos_paths, self._config)

            # Log final stats to W&B
            if self._wandb_run is not None:
                self._log_metrics(
                    {
                        "stats/total_time_minutes": stats.total_time_seconds / 60,
                        "stats/steps_per_second": stats.steps_per_second,
                        "stats/samples_per_second": stats.samples_per_second,
                        "stats/peak_gpu_memory_gb": stats.peak_gpu_memory_gb,
                    }
                )
                self._wandb_run.finish()

        self._accelerator.wait_for_everyone()
        self._accelerator.end_training()

        return saved_path, stats

    def _training_step(self, batch: dict[str, dict[str, Tensor]]) -> TrainingStepOutput:
        """Perform a single training step using the configured strategy."""
        _video_pred, model_inputs, loss = self._forward_batch(batch)

        # Sigma comes from whichever modality is generated (video preferred, else audio).
        if model_inputs.video is not None and model_inputs.video.enabled:
            sigma = model_inputs.video.sigma.detach()
        else:
            sigma = model_inputs.audio.sigma.detach()

        return TrainingStepOutput(loss=loss, sigma=sigma)

    def _forward_batch(
        self, batch: dict[str, Any], fixed: FixedDraw | None = None
    ) -> tuple[Tensor, ModelInputs, Tensor]:
        """Connectors -> strategy inputs -> forward -> per-sample loss ``[B]``.

        ``fixed`` (fixed eval) replaces the random draws and runs the unwrapped model without DDP hooks.
        """
        # Shallow copy: the connector outputs must not overwrite the raw features the fixed eval reuses.
        conditions = dict(batch["conditions"])

        if "video_prompt_embeds" in conditions:
            # New format: separate video/audio features from precompute()
            video_features = conditions["video_prompt_embeds"]
            audio_features = conditions.get("audio_prompt_embeds")
        else:
            # Legacy format: single prompt_embeds tensor — duplicate for both modalities
            video_features = conditions["prompt_embeds"]
            audio_features = conditions["prompt_embeds"]

        # create_embeddings rejects features it has no connector for (video-only run dropped it).
        if self._embeddings_processor.audio_connector is None:
            audio_features = None

        mask = conditions["prompt_attention_mask"]
        additive_mask = convert_to_additive_mask(mask, video_features.dtype)
        video_embeds, audio_embeds, attention_mask = self._embeddings_processor.create_embeddings(
            video_features, audio_features, additive_mask
        )

        conditions["video_prompt_embeds"] = video_embeds
        conditions["audio_prompt_embeds"] = audio_embeds
        conditions["prompt_attention_mask"] = attention_mask
        batch = {**batch, "conditions": conditions}

        # Use strategy to prepare training inputs (returns ModelInputs with Modality objects)
        if fixed is None:
            model_inputs = self._training_strategy.prepare_training_inputs(batch, self._timestep_sampler)
            model = self._transformer
        else:
            model_inputs = self._training_strategy.prepare_training_inputs(batch, self._timestep_sampler, fixed=fixed)
            model = self._accelerator.unwrap_model(self._transformer)

        # Run transformer forward pass with Modality-based interface
        video_pred, audio_pred = model(
            video=model_inputs.video,
            audio=model_inputs.audio,
            perturbations=None,
        )

        # Use strategy to compute loss (returns per-element [B,] for sigma-bucket tracking)
        loss = self._training_strategy.compute_loss(video_pred, audio_pred, model_inputs)
        return video_pred, model_inputs, loss

    def _load_models(self) -> None:
        """Load the transformer and embeddings processor for training."""
        # DDP-safe: LOCAL_RANK is set by accelerate before trainer init. Loading on bare
        # "cuda" would resolve to cuda:0 on every rank and crash with a device mismatch.
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        init_device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

        # Straight to the GPU: a CPU staging copy of the 22B bf16 transformer is ~44 GB of host RAM.
        logger.debug("Loading transformer...")
        self._transformer = load_transformer(
            checkpoint_path=self._config.model.model_path,
            device=init_device,
            dtype=torch.bfloat16,
        )

        logger.debug("Loading embeddings processor...")
        self._embeddings_processor = load_embeddings_processor(
            checkpoint_path=embedding_weight_paths(
                self._config.model.model_path,
                self._config.model.text_encoder_path,
            ),
            gemma_model_path=self._config.model.text_encoder_path,
            device=init_device,
            dtype=torch.bfloat16,
        )
        self._embeddings_processor.feature_extractor = None
        # Frozen: the optimizer never sees it, so without this backward fills (and never clears) its .grad.
        self._embeddings_processor.requires_grad_(False)

        # AV checkpoints carry a full audio branch (~29% of the 22B params) a video-only run never
        # executes (forward gets audio=None). Drop it before quantization to free VRAM.
        if self._audio_is_unused():
            self._strip_audio_branch(self._transformer)
            # Same for the audio embeddings connector (~760 MiB). Dropped after construction, not
            # skipped: building it keeps the RNG stream (hence LoRA init) identical.
            self._embeddings_processor.audio_connector = None
            logger.debug("Audio embeddings connector dropped (video-only run)")

        transformer_dtype = torch.bfloat16 if self._config.model.training_mode == "lora" else torch.float32
        self._transformer = self._transformer.to(dtype=transformer_dtype)

        if self._config.acceleration.quantization is not None:
            if self._config.model.training_mode == "full":
                raise ValueError("Quantization is not supported in full training mode.")

            logger.info(f'Quantizing model with "{self._config.acceleration.quantization}". This may take a while...')
            self._transformer = quantize_model(
                self._transformer,
                precision=self._config.acceleration.quantization,
            )

        self._transformer.requires_grad_(False)

    def _audio_is_unused(self) -> bool:
        """True only when no path can pass an audio modality. Strategies without ``with_audio``
        (e.g. ``flexible``, which may take audio as conditioning) are assumed to need it."""
        with_audio = getattr(self._config.training_strategy, "with_audio", None)
        if with_audio is None:
            return False
        validation_audio = self._config.validation.interval is not None and self._config.validation.generate_audio
        return not (with_audio or validation_audio)

    @staticmethod
    def _strip_audio_branch(transformer: torch.nn.Module) -> None:
        """Delete the transformer's audio branch in place to free VRAM (video-only runs).

        Safe only when the model is always called with ``audio=None`` — the audio sub-modules are
        gated behind that. ``av_ca_video_scale_shift_adaln_single`` / ``av_ca_a2v_gate_adaln_single``
        are kept: the *video* args preprocessor still references them.
        """
        # Reach the underlying LTXModel (not yet PEFT/quantization-wrapped at call time).
        model = getattr(transformer, "velocity_model", transformer)

        def drop(module: torch.nn.Module, names: list[str]) -> None:
            for name in names:
                if hasattr(module, name):
                    delattr(module, name)

        drop(
            model,
            [
                "audio_patchify_proj",
                "audio_caption_projection",
                "audio_adaln_single",
                "audio_prompt_adaln_single",
                "audio_scale_shift_table",
                "audio_norm_out",
                "audio_proj_out",
                "av_ca_audio_scale_shift_adaln_single",
                "av_ca_v2a_gate_adaln_single",
                "audio_args_preprocessor",
            ],
        )

        # Per-block audio attention/FFN/AV-cross — the bulk of the audio parameters.
        for block in getattr(model, "transformer_blocks", []):
            drop(
                block,
                [
                    "audio_attn1",
                    "audio_attn2",
                    "audio_ff",
                    "audio_to_video_attn",
                    "video_to_audio_attn",
                    "audio_scale_shift_table",
                    "scale_shift_table_a2v_ca_audio",
                    "audio_prompt_scale_shift_table",
                ],
            )

        free_gpu_memory()
        remaining = sum(p.numel() for p in model.parameters())
        logger.info(f"🔇 Stripped audio branch from the transformer (video-only run). Remaining params: {remaining:,}")

    def _collect_trainable_params(self) -> None:
        """Collect trainable parameters based on training mode."""
        if self._config.model.training_mode == "lora":
            # For LoRA training, first set up LoRA layers
            self._setup_lora()
        elif self._config.model.training_mode == "full":
            # For full training, unfreeze all transformer parameters
            self._transformer.requires_grad_(True)
        else:
            raise ValueError(f"Unknown training mode: {self._config.model.training_mode}")

        self._trainable_params = [p for p in self._transformer.parameters() if p.requires_grad]
        logger.debug(f"Trainable params count: {sum(p.numel() for p in self._trainable_params):,}")

    def _init_timestep_sampler(self) -> None:
        """Initialize the timestep sampler based on the config."""
        sampler_cls = SAMPLERS[self._config.flow_matching.timestep_sampling_mode]
        self._timestep_sampler = sampler_cls(**self._config.flow_matching.timestep_sampling_params)

    def _setup_lora(self) -> None:
        """Configure LoRA adapters for the transformer. Only called in LoRA training mode."""
        logger.debug(f"Adding LoRA adapter with rank {self._config.lora.rank}")
        if self._config.lora.use_dora:
            from ltx_trainer.dora_fast import patch_peft_dora_fast  # noqa: PLC0415

            patch_peft_dora_fast()
        lora_config = LoraConfig(
            r=self._config.lora.rank,
            lora_alpha=self._config.lora.alpha,
            target_modules=self._config.lora.target_modules,
            lora_dropout=self._config.lora.dropout,
            init_lora_weights=True,
            use_dora=self._config.lora.use_dora,
        )
        # Wrap the transformer with PEFT to add LoRA layers
        # noinspection PyTypeChecker
        self._transformer = get_peft_model(self._transformer, lora_config)

    def _load_checkpoint(self) -> None:
        """Load checkpoint if specified in config, then resolve resume state."""
        if not self._config.model.load_checkpoint:
            self._resume_state: tuple[int, TrainingState | None] = (0, None)
            return

        init = self._config.model.init_checkpoint
        # With an init, a load_checkpoint dir that does not exist yet just means nothing of this run is saved yet.
        load_exists = Path(self._config.model.load_checkpoint).exists()
        checkpoint_path = self._find_checkpoint(self._config.model.load_checkpoint) if load_exists or not init else None
        if not checkpoint_path and init:
            # Nothing of this run yet: start at step 0 from the init weights (no optimizer state, no step).
            checkpoint_path = self._find_checkpoint(init)
            if not checkpoint_path:
                raise FileNotFoundError(f"init_checkpoint {init} holds no checkpoint")
            logger.info(f"🌱 No checkpoint under {self._config.model.load_checkpoint} yet: initialising from {checkpoint_path}")
            self._load_weights(checkpoint_path)
            self._resume_state = (0, None)
            return
        if not checkpoint_path:
            logger.warning(f"⚠️ Could not find checkpoint at {self._config.model.load_checkpoint}")
            self._resume_state = (0, None)
            return

        self._loaded_checkpoint_path = checkpoint_path
        logger.info(f"📥 Loading checkpoint from {checkpoint_path}")
        self._load_weights(checkpoint_path)
        self._resume_state = self._resolve_resume_state()

    def _load_weights(self, checkpoint_path: Path) -> None:
        if self._config.model.training_mode == "full":
            self._load_full_checkpoint(checkpoint_path)
        else:  # LoRA mode
            self._load_lora_checkpoint(checkpoint_path)

    def _load_full_checkpoint(self, checkpoint_path: Path) -> None:
        """Load full model checkpoint."""
        state_dict = load_file(checkpoint_path)
        self._transformer.load_state_dict(state_dict, strict=True)

        logger.info("✅ Full model checkpoint loaded successfully")

    def _load_lora_checkpoint(self, checkpoint_path: Path) -> None:
        """Load LoRA checkpoint with DDP/FSDP compatibility."""
        state_dict = load_file(checkpoint_path)

        # Adjust layer names to match internal format.
        # (Weights are saved in ComfyUI-compatible format, with "diffusion_model." prefix)
        state_dict = {k.replace("diffusion_model.", "", 1): v for k, v in state_dict.items()}

        # Load LoRA weights and verify all weights were loaded
        base_model = self._transformer.get_base_model()
        result = set_peft_model_state_dict(base_model, state_dict)
        # A key-name mismatch would leave the adapter at its init without an error; DoRA magnitudes may be absent
        # (a plain LoRA checkpoint), every other adapter weight must load.
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        missing = [k for k in (getattr(result, "missing_keys", []) or []) if "lora_" in k and "magnitude" not in k]
        if unexpected or missing:
            raise RuntimeError(
                f"{checkpoint_path}: {len(unexpected)} unexpected keys (e.g. {unexpected[:3]}), "
                f"{len(missing)} adapter weights missing (e.g. {missing[:3]})"
            )
        logger.info(f"LoRA checkpoint: {len(state_dict)} tensors loaded, none missing or unexpected")
        if self._config.lora.use_dora and not any("lora_magnitude_vector" in k for k in state_dict):
            self._reinit_dora_magnitudes(base_model)
            logger.info("DoRA magnitudes re-initialised from W + BA: the plain LoRA checkpoint keeps its function")

        logger.info("✅ LoRA checkpoint loaded successfully")

    @staticmethod
    def _reinit_dora_magnitudes(model: torch.nn.Module) -> None:
        """Set every DoRA magnitude to the column norm of W + scaling * B @ A (peft's init with B = 0 uses W alone)."""
        for module in model.modules():
            mags = getattr(module, "lora_magnitude_vector", None)
            if not mags:
                continue
            for name, dora in mags.items():
                dora.update_layer(
                    base_layer=module.get_base_layer(),
                    lora_A=module.lora_A[name].weight,
                    lora_B=module.lora_B[name].weight,
                    scaling=module.scaling[name],
                )

    def _resolve_resume_state(self) -> tuple[int, TrainingState | None]:
        """Determine resume state by looking for a training state file next to the loaded checkpoint.
        Returns (initial_step, TrainingState or None).
        If no_resume config is set, no checkpoint loaded, or no state file found: returns (0, None).
        """
        if self._config.checkpoints.no_resume or self._loaded_checkpoint_path is None:
            return 0, None

        state = self._load_training_state(self._loaded_checkpoint_path)
        if state is None:
            return 0, None

        fp = state.config_fingerprint
        cfg = self._config
        mismatches: list[str] = []
        if fp.optimizer_type != cfg.optimization.optimizer_type:
            logger.warning(
                f"optimizer_type {fp.optimizer_type} → {cfg.optimization.optimizer_type}: optimizer state starts fresh"
            )
        if fp.scheduler_type != cfg.optimization.scheduler_type:
            logger.warning(
                f"scheduler_type {fp.scheduler_type} → {cfg.optimization.scheduler_type}: new schedule starts fresh"
            )
        if fp.training_mode != cfg.model.training_mode:
            mismatches.append(f"training_mode: {fp.training_mode} → {cfg.model.training_mode}")
        if (
            cfg.model.training_mode == "lora"
            and cfg.lora is not None
            and fp.lora_rank is not None
            and fp.lora_rank != cfg.lora.rank
        ):
            mismatches.append(f"lora_rank: {fp.lora_rank} → {cfg.lora.rank}")
        if mismatches:
            logger.warning(
                f"⚠️ Training state config mismatch ({', '.join(mismatches)}). "
                "Starting from step 0. Set checkpoints.no_resume=true to silence this warning."
            )
            return 0, None

        if state.global_step < 0:
            logger.warning(f"⚠️ Training state has invalid global_step={state.global_step!r}. Starting from step 0.")
            return 0, None
        logger.info(f"📌 Resuming from step {state.global_step}")
        return state.global_step, state

    @staticmethod
    def _load_training_state(checkpoint_path: Path) -> TrainingState | None:
        """Load training state file that corresponds to a checkpoint weights file."""
        match = re.search(r"step_(\d+)", checkpoint_path.name)
        if not match:
            return None

        step_str = match.group(1)
        state_path = checkpoint_path.parent / f"training_state_step_{step_str}.pt"

        if not state_path.exists():
            return None

        try:
            raw: dict = torch.load(state_path, map_location="cpu", weights_only=False)
            state = TrainingState.from_save_dict(raw)
            logger.info(f"📥 Loaded training state from {state_path}")
            return state
        except Exception as e:
            logger.warning(f"⚠️ Failed to load training state from {state_path}: {e}. Starting from step 0.")
            return None

    def _restore_training_state(self, training_state: TrainingState) -> bool:
        """Restore optimizer, scheduler, and RNG states from a loaded TrainingState.
        Must be called after _init_optimizer() (which calls accelerator.prepare).
        Returns True if restore succeeded, False if it failed (caller should fall back to step 0).
        """
        try:
            same_optimizer = (
                training_state.config_fingerprint.optimizer_type == self._config.optimization.optimizer_type
            )
            if same_optimizer and training_state.optimizer_state_dict is not None:
                self._optimizer.load_state_dict(training_state.optimizer_state_dict)
                logger.debug("Restored optimizer state (full mode)")

            same_scheduler = (
                training_state.config_fingerprint.scheduler_type == self._config.optimization.scheduler_type
            )
            if same_scheduler and training_state.lr_scheduler_state_dict is not None and self._lr_scheduler is not None:
                self._lr_scheduler.load_state_dict(training_state.lr_scheduler_state_dict)
                logger.debug("Restored LR scheduler state")
        except Exception as e:
            logger.warning(f"⚠️ Failed to restore training state: {e}. Starting from step 0.")
            return False

        rng = training_state.rng_states
        if self._accelerator.num_processes > 1:
            logger.debug("Skipping RNG restore in multi-process mode (only main process state was saved)")
        else:
            if rng.torch_state is not None:
                torch.random.set_rng_state(rng.torch_state)
            if rng.cuda_state is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng.cuda_state)
            logger.debug("Restored RNG states")

        return True

    def _prepare_models_for_training(self) -> None:
        """Prepare models for training with Accelerate."""

        # For FSDP + LoRA: Cast entire model to FP32.
        # FSDP requires uniform dtype across all parameters in wrapped modules.
        # In LoRA mode, PEFT creates LoRA params in FP32 while base model is BF16.
        # We cast the base model to FP32 to match the LoRA params.
        if self._accelerator.distributed_type == DistributedType.FSDP and self._config.model.training_mode == "lora":
            logger.debug("FSDP: casting transformer to FP32 for uniform dtype")
            self._transformer = self._transformer.to(dtype=torch.float32)

        # Enable gradient checkpointing if requested
        # For PeftModel, we need to access the underlying base model
        transformer = (
            self._transformer.get_base_model() if hasattr(self._transformer, "get_base_model") else self._transformer
        )

        transformer.set_gradient_checkpointing(self._config.optimization.enable_gradient_checkpointing)

        # noinspection PyTypeChecker
        self._transformer = self._accelerator.prepare(self._transformer)
        # quantize_model's non_blocking CPU copies leave ~16 GB of pinned pages in the host cache.
        torch._C._host_emptyCache()

        # Log GPU memory usage after model preparation
        vram_usage_gb = torch.cuda.memory_allocated() / 1024**3
        logger.debug(f"GPU memory usage after models preparation: {vram_usage_gb:.2f} GB")

    @staticmethod
    def _find_checkpoint(checkpoint_path: str | Path) -> Path | None:
        """Find the checkpoint file to load, handling both file and directory paths."""
        checkpoint_path = Path(checkpoint_path)

        if checkpoint_path.is_file():
            if not checkpoint_path.suffix == ".safetensors":
                raise ValueError(f"Checkpoint file must have a .safetensors extension: {checkpoint_path}")
            return checkpoint_path

        if checkpoint_path.is_dir():
            # Look for checkpoint files in the directory
            checkpoints = list(checkpoint_path.rglob("*step_*.safetensors"))

            if not checkpoints:
                return None

            # Sort by step number and return the latest
            def _get_step_num(p: Path) -> int:
                try:
                    return int(p.stem.split("step_")[1])
                except (IndexError, ValueError):
                    return -1

            # Newest first: the first whose weights read and whose training state sits beside it. Without any state
            # file (weights-only checkpoints), the newest readable weights.
            readable = []
            for p in sorted(checkpoints, key=_get_step_num, reverse=True):
                try:
                    with safe_open(p, framework="pt"):
                        pass
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"⚠️ Skipping unreadable checkpoint {p}: {e}")
                    continue
                if (p.parent / f"training_state_step_{p.stem.split('step_')[1]}.pt").exists():
                    return p
                readable.append(p)
            if readable:
                logger.warning(f"⚠️ No checkpoint under {checkpoint_path} has a training state; loading {readable[0]}")
            return readable[0] if readable else None

        else:
            raise ValueError(f"Invalid checkpoint path: {checkpoint_path}. Must be a file or directory.")

    def _batching_kwargs(self) -> dict[str, Any]:
        """The DataLoader's batching arguments, honouring the mixture-source options.

        ``source_oversample`` re-weights individual samples; ``source_homogeneous_batches`` groups the
        drawn order into single-source batches. Both need each clip's ``dataset`` tag, so they share
        one pass over the dataset. A ``batch_sampler`` is mutually exclusive with
        batch_size/shuffle/sampler/drop_last, hence the two shapes.
        """
        data_cfg = self._config.data
        batch_size = self._config.optimization.batch_size
        plain = {"batch_size": batch_size, "shuffle": True, "drop_last": True}
        if self._dataset.in_context is not None:
            # Buckets on (source, appended reference frames), so it subsumes source-homogeneous batches.
            if data_cfg.source_oversample:
                raise ValueError("data.source_oversample cannot be combined with in-context references")
            return {"batch_sampler": InContextBatchSampler(self._dataset, batch_size, seed=self._config.seed)}
        if not data_cfg.source_oversample and not data_cfg.source_homogeneous_batches:
            return plain

        sources = self._dataset.get_sample_sources()
        counts = Counter(sources)

        sampler: Sampler | None = None
        if data_cfg.source_oversample:
            weights = [data_cfg.source_oversample.get(s, 1.0) for s in sources]
            logger.info(f"Oversampling by source {data_cfg.source_oversample} over counts {dict(counts)}")
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

        if not data_cfg.source_homogeneous_batches:
            return {**plain, "shuffle": sampler is None, "sampler": sampler}

        logger.info(f"Grouping batches by source over counts {dict(counts)}")
        return {"batch_sampler": SourceHomogeneousBatchSampler(sources, batch_size, sampler)}

    def _slurm_deadline(self, previous: float | None = None) -> float | None:
        """When to stop so the final checkpoint lands inside the Slurm job's time limit; None when disabled.

        Only rank 0 asks Slurm (the others hold inf); _past_deadline broadcasts its answer every optimization step.
        """
        margin = self._config.checkpoints.stop_before_time_limit_min * 60
        job = os.environ.get("SLURM_JOB_ID")
        if not margin or not job:
            return None
        if not IS_MAIN_PROCESS:
            return math.inf
        try:
            end = subprocess.run(["squeue", "-h", "-j", job, "-o", "%e"], capture_output=True, text=True, timeout=60,
                                 check=True).stdout.strip()
            deadline = datetime.fromisoformat(end).timestamp() - margin
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            if previous is not None:  # a refresh that fails keeps the deadline already known
                return previous
            logger.warning(f"⚠️ No Slurm end time for job {job} ({e}): training runs until the time limit kills it")
            return math.inf
        if previous is None or abs(deadline - previous) > 60:
            stop = datetime.fromtimestamp(deadline).astimezone()
            logger.info(f"Stopping by {stop:%Y-%m-%d %H:%M} ({margin / 60:.0f} min before the time limit)")
        return deadline

    def _past_deadline(self, deadline: float | None) -> bool:
        """Rank 0's clock decides, so every rank stops at the same step."""
        if deadline is None:
            return False
        flag = torch.tensor([float(time.time() > deadline)], device=self._accelerator.device)
        return bool(broadcast(flag, from_process=0).item())

    def _init_dataloader(self, resume_step: int = 0) -> None:
        """Initialize the training data loader using the strategy's data sources."""
        if self._dataset is None:
            # Get data sources from the training strategy
            data_sources = self._config.training_strategy.get_data_sources()

            self._dataset = PrecomputedDataset(
                self._config.data.preprocessed_data_root,
                data_sources=data_sources,
                clip_list=self._config.data.clip_list,
                **self._training_strategy.get_dataset_options(),
            )
            logger.debug(f"Loaded dataset with {len(self._dataset):,} samples from sources: {list(data_sources)}")

        num_workers = self._config.data.num_dataloader_workers
        self._disable_async_worker_errors()
        dataloader = DataLoader(
            SafeItems(self._dataset, kill_worker_at=int(os.environ.get("LTX_DEBUG_KILL_WORKER_AT", "0"))),
            num_workers=num_workers,
            pin_memory=num_workers > 0,
            persistent_workers=num_workers > 0,
            # prefetch_factor is only a valid DataLoader arg when workers are used.
            prefetch_factor=self._config.data.prefetch_factor if num_workers > 0 else None,
            collate_fn=collate_safe,
            **self._batching_kwargs(),
        )
        # A resumed run skips the batches already trained on: every rank draws the same sequence and takes every
        # num_processes-th batch, gradient_accumulation_steps per optimization step. Exact inside an epoch; each epoch
        # boundary crossed before the stop (where accelerate pads the last round) shifts it by < num_processes batches.
        if resume_step and hasattr(dataloader.batch_sampler, "fast_forward"):
            n = resume_step * self._config.optimization.gradient_accumulation_steps * self._accelerator.num_processes
            dataloader.batch_sampler.fast_forward(n)
            logger.info(f"Data order fast-forwarded past {n:,} batches (step {resume_step})")

        self._dataloader = self._accelerator.prepare(dataloader)

    @staticmethod
    def _disable_async_worker_errors() -> None:
        """Keep PyTorch from installing its SIGCHLD handler, so a dead worker raises inside ``next()`` (which
        ``_next_batch`` recovers from) rather than wherever the main thread is (e.g. inside torch.compile)."""
        signal_handling._SIGCHLD_handler_set = True

    def _next_batch(self) -> dict:
        """The next training batch with at least one usable clip; a loader that raises (a worker killed) is rebuilt at
        the current step. Local to this rank (no collective), so the ranks stay in step."""
        empty = failures = restarts = 0
        while True:
            try:
                batch = next(self._data_iter)
            except StopIteration:
                restarts += 1
                if restarts > 1:
                    raise RuntimeError("the training DataLoader yields no batches") from None
                self._data_iter = iter(self._dataloader)
                continue
            except Exception as e:
                failures += 1
                logger.warning(
                    f"⚠️ DataLoader failed at step {self._global_step} ({type(e).__name__}: {e}); "
                    f"rebuilding it ({failures}/{MAX_LOADER_FAILURES})"
                )
                if failures >= MAX_LOADER_FAILURES:
                    raise
                old = getattr(self._dataloader, "_iterator", None)  # persistent workers live on the loader
                if old is not None and hasattr(old, "_shutdown_workers"):
                    old._shutdown_workers()
                os.environ.pop("LTX_DEBUG_KILL_WORKER_AT", None)  # the test hook kills only the first loader's worker
                self._init_dataloader(resume_step=self._global_step)
                self._data_iter = iter(self._dataloader)
                continue
            if batch is not None:
                return batch
            empty += 1
            logger.warning(f"⚠️ No usable clip in a batch at step {self._global_step}; next batch ({empty} in a row)")
            if empty >= MAX_EMPTY_BATCHES:
                raise RuntimeError(f"{empty} batches in a row had no usable clip; the data is broken, stopping")

    def _init_lora_weights(self) -> None:
        """Initialize LoRA weights for the transformer."""
        logger.debug("Initializing LoRA weights...")
        for _, module in self._transformer.named_modules():
            if isinstance(module, (BaseTunerLayer, ModulesToSaveWrapper)):
                module.reset_lora_parameters(adapter_name="default", init_lora_weights=True)

    def _init_optimizer(self) -> None:
        """Initialize the optimizer and learning rate scheduler."""
        opt_cfg = self._config.optimization

        lr = opt_cfg.learning_rate
        params = self._trainable_params
        extra = dict(opt_cfg.optimizer_params)
        if opt_cfg.optimizer_type == "adamw":
            optimizer = AdamW(params, lr=lr, **extra)
        elif opt_cfg.optimizer_type == "adamw8bit":
            # noinspection PyUnresolvedReferences
            from bitsandbytes.optim import AdamW8bit  # noqa: PLC0415

            optimizer = AdamW8bit(params, lr=lr, **extra)
        elif opt_cfg.optimizer_type == "muon":
            optimizer = self._build_muon(params, lr, extra)
        else:
            raise ValueError(f"Unknown optimizer type: {opt_cfg.optimizer_type}")

        lr_scheduler = self._create_scheduler(optimizer)

        # noinspection PyTypeChecker
        self._optimizer, self._lr_scheduler = self._accelerator.prepare(optimizer, lr_scheduler)
        # Accelerate otherwise steps the scheduler num_processes times per optimizer step.
        if self._lr_scheduler is not None:
            self._lr_scheduler.split_batches = True

    def _build_muon(self, params: list[Tensor], lr: float, extra: dict) -> torch.optim.Optimizer:
        """Muon over the trainable 2D matrices; DoRA magnitudes (1D) get an AdamW side group, other 1D params error."""
        non_2d = [tuple(p.shape) for p in params if p.ndim != 2]
        # match_rms_adamw scales the orthogonalised step so AdamW learning rates carry over.
        kwargs = {"weight_decay": 0.0, "adjust_lr_fn": "match_rms_adamw", **extra}
        if non_2d and self._config.lora is not None and self._config.lora.use_dora:
            from ltx_trainer.muon_adamw import MuonAdamW  # noqa: PLC0415

            logger.info(
                f"Muon on {len(params) - len(non_2d)} matrices + AdamW on {len(non_2d)} vectors: lr={lr:.2e} {kwargs}"
            )
            return MuonAdamW(params, lr=lr, muon_kwargs=kwargs, adamw_kwargs={"weight_decay": 0.0})
        if non_2d:
            raise ValueError(f"optimizer_type=muon needs every trainable param to be 2D; found {non_2d[:3]}")
        logger.info(f"Muon on {len(params)} matrices: lr={lr:.2e} {kwargs}")
        return torch.optim.Muon(params, lr=lr, **kwargs)

    def _create_scheduler(self, optimizer: torch.optim.Optimizer) -> LRScheduler | None:
        """Create learning rate scheduler based on config."""
        scheduler_type = self._config.optimization.scheduler_type
        params = dict(self._config.optimization.scheduler_params or {})
        # `total_iters` override lets a resumed run decay over its remaining steps only.
        steps = params.pop("total_iters", self._config.optimization.steps)
        warmup = int(params.pop("warmup_steps", 0))

        if scheduler_type is None:
            return None

        if scheduler_type == "linear":
            scheduler = LinearLR(
                optimizer,
                start_factor=params.pop("start_factor", 1.0),
                end_factor=params.pop("end_factor", 0.1),
                total_iters=steps,
                **params,
            )
        elif scheduler_type == "cosine":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=steps,
                eta_min=params.pop("eta_min", 0),
                **params,
            )
        elif scheduler_type == "cosine_with_restarts":
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=params.pop("T_0", steps // 4),
                T_mult=params.pop("T_mult", 1),
                eta_min=params.pop("eta_min", 5e-5),
                **params,
            )
        elif scheduler_type == "polynomial":
            scheduler = PolynomialLR(
                optimizer,
                total_iters=steps,
                power=params.pop("power", 1.0),
                **params,
            )
        elif scheduler_type == "step":
            scheduler = StepLR(
                optimizer,
                step_size=params.pop("step_size", steps // 2),
                gamma=params.pop("gamma", 0.1),
                **params,
            )
        elif scheduler_type == "constant":
            # With warmup_steps: a linear ramp to the base lr, then flat (LinearLR holds its end factor). Without: none.
            if warmup:
                return LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup)
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler type: {scheduler_type}")

        if warmup and scheduler is not None:
            ramp = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup)
            scheduler = SequentialLR(optimizer, [ramp, scheduler], milestones=[warmup])
        return scheduler

    def _setup_accelerator(self) -> None:
        """Initialize the Accelerator with the appropriate settings."""

        # find_unused_parameters=True keeps DDP happy when LoRA targets a branch the forward
        # pass skips (e.g. audio LoRA with `with_audio: false`, or short module patterns like
        # "to_k" that match the audio branch unintentionally). It's a no-op for FSDP and
        # single-GPU runs. The probing cost is paid only on the first step.
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)

        # All distributed setup (DDP/FSDP, number of processes, etc.) is controlled by
        # the user's Accelerate configuration (accelerate config / accelerate launch).
        self._accelerator = Accelerator(
            mixed_precision=self._config.acceleration.mixed_precision_mode,
            # Not synced with the dataloader: an epoch end would otherwise force an update on a partial accumulation
            # and put the step count (saves, evals, the deadline stop) out of phase with the accumulation.
            gradient_accumulation_plugin=GradientAccumulationPlugin(
                num_steps=self._config.optimization.gradient_accumulation_steps, sync_with_dataloader=False
            ),
            # Ranks wait in a collective while rank 0 writes a checkpoint to shared NFS: an hour, not torch's 10 min.
            kwargs_handlers=[ddp_kwargs, InitProcessGroupKwargs(timeout=timedelta(minutes=60))],
        )

        if self._accelerator.num_processes > 1:
            logger.info(
                f"{self._accelerator.distributed_type.value} distributed training enabled "
                f"with {self._accelerator.num_processes} processes"
            )

            local_batch = self._config.optimization.batch_size
            global_batch = self._config.optimization.batch_size * self._accelerator.num_processes
            logger.info(f"Local batch size: {local_batch}, global batch size: {global_batch}")

        # Log torch.compile status from Accelerate's dynamo plugin
        is_compile_enabled = (
            hasattr(self._accelerator.state, "dynamo_plugin") and self._accelerator.state.dynamo_plugin.backend != "NO"
        )
        if is_compile_enabled:
            plugin = self._accelerator.state.dynamo_plugin
            logger.info(f"🔥 torch.compile enabled via Accelerate: backend={plugin.backend}, mode={plugin.mode}")

            if self._accelerator.distributed_type == DistributedType.FSDP:
                logger.warning(
                    "⚠️ FSDP + torch.compile is experimental and may hang on the first training iteration. "
                    "If this occurs, disable torch.compile by removing dynamo_config from your Accelerate config."
                )

        if self._accelerator.distributed_type == DistributedType.FSDP and self._config.acceleration.quantization:
            logger.warning(
                f"FSDP with quantization ({self._config.acceleration.quantization}) may have compatibility issues."
                "Monitor training stability and consider disabling quantization if issues arise."
            )

    @contextlib.contextmanager
    def _offloaded_optimizer_state(self) -> Iterator[None]:
        """Context manager that offloads optimizer state to CPU during validation.
        Opt-in via `acceleration.offload_optimizer_during_validation`. Frees VRAM for
        validation video generation when optimizer state is large (e.g. full fine-tune
        AdamW, high-rank LoRA). No-op for FSDP (sharded state -- manual `.cpu()` breaks
        metadata).
        """
        enabled = (
            self._config.acceleration.offload_optimizer_during_validation
            and self._accelerator.distributed_type != DistributedType.FSDP
        )

        # Track exactly which tensors we move so we don't promote ones that were
        # intentionally on CPU (e.g. AdamW's `step` scalar on recent PyTorch).
        offloaded: list[tuple[dict, str]] = []
        if enabled:
            offloaded_bytes = 0
            for state in self._optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor) and v.is_cuda:
                        offloaded.append((state, k))
                        offloaded_bytes += v.nbytes
            if offloaded:
                logger.info(f"Offloading optimizer state to CPU ({offloaded_bytes / 1e9:.1f} GB)")
                for state, k in offloaded:
                    state[k] = state[k].cpu()

        try:
            yield
        finally:
            device = self._accelerator.device
            for state, k in offloaded:
                state[k] = state[k].to(device)

    def _run_validation(self, progress: TrainingProgress) -> list[Path]:
        """Run distributed validation by delegating to the ValidationRunner.
        Each rank generates its assigned subset of validation samples (round-robin by
        `process_index`/`num_processes`), so all GPUs stay busy and no rank idles long
        enough to trigger NCCL timeouts. Paths are gathered across ranks so rank 0 has
        the full list for W&B logging.
        Under FSDP with multiple processes, ranks pad with extra generate passes
        (same sample, no disk write) so every rank runs the same number of forwards --
        avoids collective mismatch.
        Note: Multi-node training requires a shared filesystem so rank 0 can read
        videos written by other ranks.
        """
        self._optimizer.zero_grad(set_to_none=True)
        free_gpu_memory()

        num_samples = len(self._config.validation.samples)
        if num_samples == 0:
            return []

        rank = self._accelerator.process_index
        world_size = self._accelerator.num_processes

        rank_indices = list(range(rank, num_samples, world_size))
        work_items: list[tuple[int, bool]] = [(i, True) for i in rank_indices]
        if self._accelerator.distributed_type == DistributedType.FSDP and world_size > 1:
            # FSDP forwards run collective ops; pad short ranks with no-save duplicates so
            # every rank executes the same number of forwards. A rank with empty
            # rank_indices (world_size > num_samples) still pads with sample 0 to stay in
            # sync with the others.
            max_per_rank = math.ceil(num_samples / world_size)
            pad_seed = rank_indices[-1] if rank_indices else 0
            work_items += [(pad_seed, False)] * (max_per_rank - len(work_items))

        # W&B logging is handled by the trainer (after gathering across ranks),
        # so we always pass wandb_run=None to the runner.
        sampled = self._validation_runner.run(
            transformer=self._transformer,
            step=self._global_step,
            output_dir=Path(self._config.output_dir),
            device=self._accelerator.device,
            progress=progress,
            wandb_run=None,
            work_items=work_items,
        )

        if world_size > 1:
            sampled = sorted(gather_object(sampled), key=lambda x: x[0])

        paths = [p for _, p in sampled]

        if (
            self._accelerator.is_main_process
            and paths
            and self._config.wandb.log_validation_videos
            and self._wandb_run is not None
        ):
            self._validation_runner.log_to_wandb(self._wandb_run, paths, self._global_step)

        # Non-main ranks must not reach checkpoint collectives while main is still logging to W&B.
        self._accelerator.wait_for_everyone()

        return paths

    def _init_fixed_eval(self) -> None:
        """Loader over the fixed eval clips in list order; batches are dealt round-robin over ranks."""
        cfg = self._config.fixed_eval
        self._fixed_eval = None
        self._fixed_eval_prev: dict[str, dict[str, Any]] | None = None
        if cfg.clip_list is None:
            return
        if not isinstance(self._training_strategy, KeyframeConditioningStrategy):
            raise ValueError("fixed_eval requires the keyframe_conditioning training strategy")

        rows = [
            line.split("\t")
            for line in Path(cfg.clip_list).expanduser().read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        paths = [r[0].strip() for r in rows]
        subsets = {r[0].strip(): (r[1].strip() if len(r) > 1 else "eval") for r in rows}
        options = self._training_strategy.get_dataset_options()
        options.pop("sibling_cond_frames", None)
        options.pop("caption_shift_p", None)  # the fixed eval is always unshifted
        dataset = PrecomputedDataset(
            self._config.data.preprocessed_data_root,
            data_sources=self._config.training_strategy.get_data_sources(),
            clip_list=paths,
            **options,
        )
        index_of = {dataset.rel_path(i): i for i in range(len(dataset))}
        missing = [p for p in paths if p not in index_of]
        if missing:
            raise FileNotFoundError(f"fixed_eval: {len(missing)} listed clips not found, e.g. {missing[:3]}")
        # In-context items are grouped by their appended length so each batch collates; list order otherwise.
        groups: dict[int, list] = defaultdict(list)
        for p in paths:
            item = dataset.fixed_item(index_of[p])
            groups[dataset.icl_length(item)].append(item)
        batches = [g[i : i + cfg.batch_size] for g in groups.values() for i in range(0, len(g), cfg.batch_size)]
        rank, world = self._accelerator.process_index, self._accelerator.num_processes
        workers = min(4, self._config.data.num_dataloader_workers)
        loader = DataLoader(SafeItems(dataset), batch_sampler=batches[rank::world], num_workers=workers,
                            pin_memory=workers > 0, collate_fn=collate_safe)
        self._fixed_eval = (dataset, loader, subsets)

        eval_dir = Path(self._config.output_dir) / "fixed_eval"
        previous = sorted(eval_dir.glob("step_*.json"))
        if previous:
            self._fixed_eval_prev = json.loads(previous[-1].read_text())["clips"]
            logger.info(f"Fixed eval: paired baseline restored from {previous[-1].name}")
        logger.info(
            f"Fixed eval: {len(paths)} clips x {len(cfg.sigmas)} sigmas"
            f"{' x 2 captions' if cfg.conditional_gap else ''} every {cfg.interval} steps"
        )

    @staticmethod
    def _wrong_caption_perm(glosses: list[list[str]] | None, batch_size: int) -> list[int]:
        """Row permutation pairing every clip with another clip's caption that names none of its glosses."""
        if glosses is None or batch_size < 2:
            return [(i + 1) % batch_size for i in range(batch_size)]
        for shift in range(1, batch_size):
            perm = [(i + shift) % batch_size for i in range(batch_size)]
            if all(not set(glosses[i]) & set(glosses[j]) for i, j in enumerate(perm)):
                return perm
        logger.warning("fixed_eval: no gloss-disjoint caption permutation in this batch; using shift 1")
        return [(i + 1) % batch_size for i in range(batch_size)]

    @torch.no_grad()
    def _run_fixed_eval(self) -> None:
        """Forward the fixed clips at fixed sigmas and noise; log paired changes and the conditional gap."""
        cfg = self._config.fixed_eval
        dataset, loader, subsets = self._fixed_eval
        strategy: KeyframeConditioningStrategy = self._training_strategy
        model = self._accelerator.unwrap_model(self._transformer)
        was_training = model.training
        model.eval()
        t0 = time.time()

        records: dict[str, dict[str, Any]] = {}
        for cpu_batch in loader:
            if cpu_batch is None:
                continue
            batch = send_to_device(cpu_batch, self._accelerator.device)
            names = [dataset.rel_path(int(i)) for i in batch["idx"]]
            latents = batch["latents"]["latents"]
            raw_glosses = batch["latents"].get("glosses")
            glosses = [json.loads(g) for g in raw_glosses] if raw_glosses is not None else None
            noise = fixed_eval_noise(names, tuple(latents.shape[1:]), cfg.seed)
            perm = self._wrong_caption_perm(glosses, len(names)) if cfg.conditional_gap else None
            wrong = None
            if perm is not None:
                # The wrong row brings its caption and, in-context, its references (gloss-disjoint by the perm).
                conditions = {k: (v[perm] if isinstance(v, Tensor) else v) for k, v in batch["conditions"].items()}
                wrong_latents = {
                    k: (v[perm] if isinstance(v, Tensor) and k.startswith("icl_ref_") else v)
                    for k, v in batch["latents"].items()
                }
                wrong = {**batch, "conditions": conditions, "latents": wrong_latents}
            for name in names:
                records[name] = {"subset": subsets[name], "sigma": {}}
            for sigma in cfg.sigmas:
                fixed = FixedDraw(sigma=torch.full((len(names),), sigma), noise=noise)
                video_pred, inputs, _ = self._forward_batch(batch, fixed=fixed)
                losses = strategy.region_losses(video_pred, inputs)
                if wrong is not None:
                    video_pred_w, inputs_w, _ = self._forward_batch(wrong, fixed=fixed)
                    losses_w = strategy.region_losses(video_pred_w, inputs_w)
                    losses.update({f"gap_{k}": losses_w[k] - v for k, v in list(losses.items())})
                for i, name in enumerate(names):
                    records[name]["sigma"][f"{sigma:g}"] = {k: float(v[i]) for k, v in losses.items()}

        gathered = gather_object([records]) if self._accelerator.num_processes > 1 else [records]
        if IS_MAIN_PROCESS:
            merged = {k: v for part in gathered for k, v in part.items()}
            metrics = self._fixed_eval_metrics(merged, self._fixed_eval_prev)
            metrics["eval/seconds"] = time.time() - t0
            eval_dir = Path(self._config.output_dir) / "fixed_eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / f"step_{self._global_step:05d}.json").write_text(
                json.dumps({"step": self._global_step, "sigmas": cfg.sigmas, "metrics": metrics, "clips": merged})
            )
            self._fixed_eval_prev = merged
            self._log_metrics({**metrics, "train/global_step": self._global_step})
            summary = ", ".join(f"{k.removeprefix('eval/')}={v:.4f}" for k, v in metrics.items() if k.count("/") == 1)
            logger.info(f"Fixed eval @ step {self._global_step}: {summary}")

        model.train(was_training)
        self._accelerator.wait_for_everyone()

    @staticmethod
    def _fixed_eval_metrics(
        clips: dict[str, dict[str, Any]], prev: dict[str, dict[str, Any]] | None
    ) -> dict[str, float]:
        """Means per subset (and overall) of every recorded quantity, plus paired deltas against ``prev``."""
        by_subset: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        for name, rec in clips.items():
            by_subset[rec["subset"]].append((name, rec))
        if len(by_subset) > 1:
            by_subset["all"] = list(clips.items())

        def mean(values: list[float]) -> float:
            return sum(values) / len(values) if values else float("nan")

        metrics: dict[str, float] = {}
        for subset, items in by_subset.items():
            prefix = "eval" if subset == "all" else f"eval/{subset}"
            keys = sorted({k for _, rec in items for sig in rec["sigma"].values() for k in sig})
            for key in keys:
                per_sigma: dict[str, list[float]] = defaultdict(list)
                for _, rec in items:
                    for sigma, vals in rec["sigma"].items():
                        per_sigma[sigma].append(vals[key])
                label = key if key.startswith("gap_") else f"loss_{key}"
                metrics[f"{prefix}/{label}"] = mean([v for vs in per_sigma.values() for v in vs])
                for sigma, vs in per_sigma.items():
                    metrics[f"{prefix}/{label}_s{sigma}"] = mean(vs)
                if key.startswith("gap_"):
                    wins = [v > 0 for vs in per_sigma.values() for v in vs]
                    metrics[f"{prefix}/{key.replace('gap_', 'gapacc_')}"] = mean([float(w) for w in wins])
                if prev is not None:
                    deltas = [
                        vals[key] - prev[name]["sigma"][sigma][key]
                        for name, rec in items
                        if name in prev
                        for sigma, vals in rec["sigma"].items()
                        if sigma in prev[name]["sigma"] and key in prev[name]["sigma"][sigma]
                    ]
                    if len(deltas) > 1:
                        m = mean(deltas)
                        sd = (sum((d - m) ** 2 for d in deltas) / (len(deltas) - 1)) ** 0.5
                        metrics[f"{prefix}/d{label}"] = m
                        metrics[f"{prefix}/d{label}_ci95"] = 1.96 * sd / len(deltas) ** 0.5
        return metrics

    @staticmethod
    def _log_training_stats(stats: TrainingStats) -> None:
        """Log training statistics."""
        stats_str = (
            "📊 Training Statistics:\n"
            f" - Total time: {stats.total_time_seconds / 60:.1f} minutes\n"
            f" - Training speed: {stats.steps_per_second:.2f} steps/second\n"
            f" - Samples/second: {stats.samples_per_second:.2f}\n"
            f" - Peak GPU memory: {stats.peak_gpu_memory_gb:.2f} GB"
        )
        if stats.num_processes > 1:
            stats_str += f"\n - Number of processes: {stats.num_processes}\n"
            stats_str += f" - Global batch size: {stats.global_batch_size}"
        logger.info(stats_str)

    def _save_checkpoint(self) -> Path | None:
        """Save the model weights."""
        is_lora = self._config.model.training_mode == "lora"
        is_fsdp = self._accelerator.distributed_type == DistributedType.FSDP

        # Prepare paths
        save_dir = Path(self._config.output_dir) / "checkpoints"
        prefix = "lora" if is_lora else "model"
        filename = f"{prefix}_weights_step_{self._global_step:05d}.safetensors"
        saved_weights_path = save_dir / filename

        # Get state dict (collective operation - all processes must participate)
        self._accelerator.wait_for_everyone()
        state_dict = self._accelerator.get_state_dict(self._transformer)

        # Only the main process saves the checkpoint
        if not self._accelerator.is_main_process:
            return None

        save_dir.mkdir(exist_ok=True, parents=True)

        # For LoRA: extract only adapter weights; for full: use as-is
        if is_lora:
            unwrapped = self._accelerator.unwrap_model(self._transformer, keep_torch_compile=False)
            # For FSDP, pass the gathered state dict since model params aren't directly accessible
            state_dict = get_peft_model_state_dict(unwrapped, state_dict=state_dict if is_fsdp else None)

            # Remove "base_model.model." prefix added by PEFT
            state_dict = {k.replace("base_model.model.", "", 1): v for k, v in state_dict.items()}

            # Convert to ComfyUI-compatible format (add "diffusion_model." prefix)
            state_dict = {f"diffusion_model.{k}": v for k, v in state_dict.items()}

        # Determine save precision
        save_dtype = torch.bfloat16 if self._config.checkpoints.precision == "bfloat16" else torch.float32

        # Cast to configured precision. safetensors rejects non-contiguous tensors, and casting
        # a non-contiguous parameter keeps it non-contiguous.
        state_dict = {k: v.to(save_dtype).contiguous() if isinstance(v, Tensor) else v for k, v in state_dict.items()}

        # The state first, then the weights via a temp file: a checkpoint whose weights exist is complete, and a save cut
        # short (time limit, full disk, node loss) leaves the previous checkpoint as the newest one.
        self._save_training_state(save_dir)
        tmp_path = saved_weights_path.with_name(saved_weights_path.name + ".tmp")
        save_file(state_dict, tmp_path, metadata=self._build_checkpoint_metadata())
        os.replace(tmp_path, saved_weights_path)

        rel_path = saved_weights_path.relative_to(self._config.output_dir)
        logger.info(f"💾 {prefix.capitalize()} weights for step {self._global_step} saved in {rel_path}")

        if saved_weights_path not in self._checkpoint_paths:  # a stop on a save step saves the same step again
            self._checkpoint_paths.append(saved_weights_path)
        self._cleanup_checkpoints()

        return saved_weights_path

    def _adopt_resumed_checkpoints(self) -> None:
        """A chained job counts the checkpoints of the run it resumed toward ``keep_last_n``, so they are pruned as
        new ones land instead of piling up one run directory per job."""
        loaded = self._loaded_checkpoint_path
        if loaded is None or self._resume_state[1] is None:
            return
        older = [p for p in loaded.parent.glob("*step_*.safetensors") if _step_of(p) <= _step_of(loaded)]
        self._checkpoint_paths = sorted(older, key=_step_of)
        states = [p.parent / f"training_state_step_{_step_of(p):05d}.pt" for p in self._checkpoint_paths]
        self._training_state_paths = [p for p in states if p.exists()]

    def _cleanup_checkpoints(self) -> None:
        """Clean up old checkpoints."""
        if 0 < self._config.checkpoints.keep_last_n < len(self._checkpoint_paths):
            checkpoints_to_remove = self._checkpoint_paths[: -self._config.checkpoints.keep_last_n]
            keep_every = self._config.checkpoints.keep_every_n_steps
            for old_checkpoint in checkpoints_to_remove:
                if keep_every and _step_of(old_checkpoint) % keep_every == 0:
                    continue  # a permanent snapshot (its training state is still pruned)
                if old_checkpoint.exists():
                    old_checkpoint.unlink()
                    logger.info(f"Removed old checkpoint: {old_checkpoint}")
            self._checkpoint_paths = self._checkpoint_paths[-self._config.checkpoints.keep_last_n :]

    def _save_training_state(self, save_dir: Path) -> None:
        """Save training state alongside checkpoint for resume.
        Respects checkpoints.save_training_state config:
        - "full": optimizer + scheduler + RNG + step
        - "minimal": scheduler + RNG + step only
        - "off": skip entirely
        """
        if not IS_MAIN_PROCESS:
            return

        mode = self._config.checkpoints.save_training_state
        if mode == "off":
            return

        is_fsdp = self._accelerator.distributed_type == DistributedType.FSDP

        optimizer_state = None
        if mode == "full":
            if is_fsdp:
                logger.warning(
                    "⚠️ save_training_state='full' is not supported with FSDP. "
                    "Saving 'minimal' state (scheduler + RNG only)."
                )
            else:
                optimizer_state = self._optimizer.state_dict()

        state = TrainingState(
            global_step=self._global_step,
            config_fingerprint=ConfigFingerprint(
                optimizer_type=self._config.optimization.optimizer_type,
                scheduler_type=self._config.optimization.scheduler_type,
                training_mode=self._config.model.training_mode,
                lora_rank=self._config.lora.rank if self._config.lora is not None else None,
            ),
            rng_states=RngStates(
                torch_state=torch.random.get_rng_state(),
                cuda_state=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            ),
            lr_scheduler_state_dict=self._lr_scheduler.state_dict() if self._lr_scheduler is not None else None,
            optimizer_state_dict=optimizer_state,
            wandb_run_id=self._wandb_run.id if self._wandb_run is not None else None,
        )

        state_path = save_dir / f"training_state_step_{self._global_step:05d}.pt"
        tmp_path = state_path.with_suffix(".pt.tmp")
        try:
            torch.save(state.to_save_dict(), tmp_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        tmp_path.rename(state_path)

        file_size_gb = state_path.stat().st_size / (1024**3)
        if file_size_gb > 1.0 and not self._training_state_size_warned:
            self._training_state_size_warned = True
            logger.warning(
                f"⚠️ Training state file is {file_size_gb:.1f} GB (full mode includes optimizer state). "
                f'Set checkpoints.save_training_state="minimal" to save only scheduler/RNG/step (~few KB), '
                f'or "off" to disable entirely.'
            )

        if not self._training_state_paths or self._training_state_paths[-1] != state_path:
            self._training_state_paths.append(state_path)
        self._cleanup_training_states()

        rel_path = state_path.relative_to(self._config.output_dir)
        logger.debug(f"Training state saved to {rel_path}")

    def _cleanup_training_states(self) -> None:
        """Clean up old training state files, using the same keep_last_n as checkpoints."""
        keep_n = self._config.checkpoints.keep_last_n
        if 0 < keep_n < len(self._training_state_paths):
            to_remove = self._training_state_paths[:-keep_n]
            for old_state in to_remove:
                if old_state.exists():
                    old_state.unlink()
                    logger.debug(f"Removed old training state: {old_state}")
            self._training_state_paths = self._training_state_paths[-keep_n:]

    def _build_checkpoint_metadata(self) -> dict[str, str]:
        """Build metadata dictionary for safetensors checkpoint.
        Delegates to the training strategy to get strategy-specific metadata
        that downstream inference pipelines may need.
        Returns:
            Dictionary of string key-value pairs for safetensors metadata.
            Values are converted to strings for safetensors compatibility.
        """
        raw_metadata = self._training_strategy.get_checkpoint_metadata()
        # Convert all values to strings for safetensors compatibility
        metadata = {k: str(v) for k, v in raw_metadata.items()}
        if metadata:
            logger.info(f"Saving checkpoint metadata: {metadata}")
        return metadata

    def _save_config(self) -> None:
        """Save the training configuration as a YAML file in the output directory."""
        if not IS_MAIN_PROCESS:
            return

        config_path = Path(self._config.output_dir) / "training_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self._config.model_dump(), f, default_flow_style=False, indent=2)

        logger.info(f"💾 Training configuration saved to: {config_path.relative_to(self._config.output_dir)}")

    def _init_wandb(self, resume_run_id: str | None = None) -> None:
        """Initialize Weights & Biases run, resuming an existing run if its id is provided."""
        if not self._config.wandb.enabled or not IS_MAIN_PROCESS:
            self._wandb_run = None
            return

        wandb_config = self._config.wandb
        # Keep the wandb/ dir with the run's own outputs instead of the launch cwd.
        wandb_dir = Path(self._config.output_dir)
        wandb_dir.mkdir(parents=True, exist_ok=True)
        init_kwargs: dict[str, Any] = {
            "dir": str(wandb_dir),
            "project": wandb_config.project,
            "entity": wandb_config.entity,
            "name": Path(self._config.output_dir).name,
            "tags": wandb_config.tags,
            "config": self._config.model_dump(),
        }
        if resume_run_id is not None and wandb_config.resume:
            init_kwargs["id"] = resume_run_id
            init_kwargs["resume"] = "must"
        run = wandb.init(**init_kwargs)
        self._wandb_run = run

    def _log_metrics(self, metrics: dict[str, float]) -> None:
        """Log metrics to Weights & Biases."""
        if self._wandb_run is not None:
            self._wandb_run.log(metrics)
