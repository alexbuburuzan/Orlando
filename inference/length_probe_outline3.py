"""[v3: env OUTLINE_KIND = per_signer (default, as v2) or a key of generic_outlines.pt (test4_mean, bobsl_t0.25 /
0.5 / 0.75: one outline for every clip, from the 4 test outlines or the average BOBSL training footprint).]
Text-only length_probe with outline tokens and a smooth background, all inside the generation, no post-processing:
  FILL=adaptive  at every denoising step the dropped tokens' x0 is the median of the model's own x0 prediction over the
                 outline's outer ring (kept target tokens on the outline's edge, mostly backdrop), so the outside takes
                 the backdrop the model is painting instead of a fixed colour (FILL=fixed: bg_fill.pt colour, as v1).
  FULL_LAST=k    the last k denoising steps forward every token (outline drop only while the content forms), so the
                 transformer itself blends the seam; DISTILLED sigmas 1.0 .994 .988 .981 .975 .909 .725 .422.
Outline = the spec image's silhouette + 1 ring (outline_masks.pt); only its shape (and for FILL=fixed its backdrop colour)
comes from the image."""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/ltx-trainer/scripts"))
from ltx_trainer import bg_tokens as bt  # noqa: E402

HERE = Path(__file__).parent
OUTLINE = torch.load(HERE / "outline_masks.pt")
FILLS = torch.load(HERE / "bg_fill.pt")
KIND = os.environ.get("OUTLINE_KIND", "per_signer")
GENERIC = torch.load(HERE / "generic_outlines.pt")
MODE = os.environ.get("FILL", "adaptive")
FULL_LAST = int(os.environ.get("FULL_LAST", "0"))
st = bt.install_token_drop()
st["cfg"] = bt.SamplingDropConfig(rule="prior")
CUR: dict = {}
_plan = bt.TokenDropDenoiser._plan


def _plan2(self, state):
    _plan(self, state)
    assert self.stats.get("rule") == "prior", self.stats
    b, n, c = state.latent.shape
    f, h, w = self.target_grid
    hw = h * w
    k = CUR["keep"].float()[None, None]
    ring = CUR["keep"] & ~((-F.max_pool2d(-k, 3, 1, 1))[0, 0] > 0.5)  # outline edge: kept, not in the 1-ring erosion
    edge = torch.zeros(n, dtype=torch.bool)
    edge[: f * hw] = ring.reshape(-1).repeat(f)
    self.edge_sel = edge.to(state.latent.device)[self.keep_idx]  # [B, K] kept token is on the edge
    self.fill = CUR["fixed"].to(state.latent.device, state.latent.dtype).view(1, 1, c).expand(b, 1, c)
    if not CUR.get("logged"):
        CUR["logged"] = 1
        print(f"[outline2] kept {self.stats['kept']} / {n}, edge {int(ring.sum())} per frame, fill {MODE}, "
              f"full-token last {FULL_LAST} steps, outline {KIND} ({int(CUR['keep'].sum())} / 256)", flush=True)


def _call(self, transformer, video_state, audio_state, sigmas, step_index):
    from dataclasses import replace  # noqa: PLC0415

    from ltx_pipelines.utils.denoisers import DenoisedLatentResult  # noqa: PLC0415
    from ltx_pipelines.utils.helpers import modality_from_latent_state  # noqa: PLC0415

    sigma = sigmas[step_index]
    if self.keep_idx is None:
        self._plan(video_state)
    full = modality_from_latent_state(video_state, self.v_context, sigma.expand(video_state.latent.shape[0]))
    audio = (
        modality_from_latent_state(audio_state, self.a_context, sigma.expand(audio_state.latent.shape[0]))
        if audio_state is not None
        else None
    )
    if step_index >= len(sigmas) - 1 - FULL_LAST:  # the last FULL_LAST steps: every token, the model blends the seam
        den, den_a = transformer(video=full, audio=audio, perturbations=None)
        return DenoisedLatentResult.result_or_none(denoised=den), DenoisedLatentResult.result_or_none(denoised=den_a)
    idx = self.keep_idx
    kw = {
        "latent": bt.gather_tokens(full.latent, idx),
        "timesteps": bt.gather_tokens(full.timesteps, idx),
        "positions": bt.gather_tokens(full.positions, idx, dim=2),
    }
    if full.keyframes_mask is not None:
        kw["keyframes_mask"] = bt.gather_tokens(full.keyframes_mask, idx)
    if full.attention_mask is not None:
        kw["attention_mask"] = bt.gather_tokens(bt.gather_tokens(full.attention_mask, idx, dim=1), idx, dim=2)
    kept, den_a = transformer(video=replace(full, **kw), audio=audio, perturbations=None)
    if MODE == "adaptive":  # the model's own backdrop: median x0 over the kept edge tokens, per sample
        fill = torch.stack([kept[i][self.edge_sel[i]].float().median(0).values for i in range(kept.shape[0])])
        fill = fill[:, None].to(kept.dtype)
    else:
        fill = self.fill.to(kept.dtype)
    den = fill.expand(kept.shape[0], video_state.latent.shape[1], kept.shape[-1]).clone()
    den.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, den.shape[-1]), kept)
    return DenoisedLatentResult.result_or_none(denoised=den), DenoisedLatentResult.result_or_none(denoised=den_a)


bt.TokenDropDenoiser._plan = _plan2
bt.TokenDropDenoiser.__call__ = _call
import sequence_gen as sg  # noqa: E402

_gen = sg.generate


def _generate(pipe, prompt, cond_png, cond_frame_idx, spans, words, num_frames, *a, **k):
    if isinstance(cond_frame_idx, list):  # length_probe passes image_frames since 91cb151: [] = text only, [0] = frame 0
        assert len(cond_frame_idx) <= 1, cond_frame_idx
        cond_frame_idx = cond_frame_idx[0] if cond_frame_idx else None
    assert cond_frame_idx in (None, 0), "outline arm: text only (--cond none) or the reference image at frame 0 (--cond frame0)"
    name = Path(cond_png).name
    res = sg.RESOLUTION
    assert res % 512 == 0, res  # outlines are on the 512 token grid (16x16); 1024 repeats each token 2x2
    st["grid"] = ((num_frames - 1) // 8 + 1, res // 32, res // 32)
    keep = OUTLINE[name] if KIND == "per_signer" else GENERIC[KIND]
    r = res // 512
    st["keep"] = CUR["keep"] = keep.bool().repeat_interleave(r, 0).repeat_interleave(r, 1)
    CUR["fixed"] = FILLS[name.rsplit("__", 1)[1].removesuffix(".png")]
    return _gen(pipe, prompt, cond_png, cond_frame_idx, spans, words, num_frames, *a, **k)


sg.generate = _generate
import length_probe as lp  # noqa: E402

lp.sg.generate = _generate
lp.main()
