"""Default-setting render (lp_extra_kf.py: frame 0 held + caption shift SHIFT_T + same image at EXTRA_KF) with
in-context clips. For a spec entry with "icl": the caption names no sign (signfuse `placeholder` clause, default
[SPEECH] line) and its "refs" (paths under the in-context store) are appended as clean tokens stretched over "ref_spans",
moved by SHIFT_T like the caption frame numbers and latents 1.. (trainer: _inject_references adds the shift).
NOCLIP=1 renders the same caption without the clip (floor)."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/ltx-trainer/scripts"))
T = int(os.environ.get("SHIFT_T", "0")); NOCLIP = os.environ.get("NOCLIP") == "1"
RL = Path(os.environ.get("REF_ROOT", "data/latents/cfrefs_f161_final_ltx25/ref_latents"))
CKPT = Path(sys.argv[sys.argv.index("render") + 1])
SPEC = {c["name"]: c for c in json.loads(Path(sys.argv[sys.argv.index("--custom") + 1]).read_text())}
import eval as qe  # noqa: E402
import length_probe as lp  # noqa: E402
import sequence_gen as sg  # noqa: E402
import signfuse.data.prompts as sp  # noqa: E402
_bsp, _cc, _gen, CUR, _shown = sp.build_spots_prompt, lp.custom_clips, sg.generate, {}, []

def _prompt(spots, **k):
    if CUR.get("spec", {}).get("icl"):
        k = {**k, "reference": "placeholder", "mouthings": []}
    return _bsp(spots, **k)

def _custom(args, vocab, spec):
    CUR["spec"] = spec
    try:
        return _cc(args, vocab, spec)
    finally:
        CUR.clear()

def _generate(pipe, prompt, cond_png, cond_idx, spans, labels, nf, stem, seed, **k):
    c = SPEC[Path(stem).name]
    if c.get("icl"):
        assert "the sign shown in the reference" in prompt and "the gloss" not in prompt and "say \"" not in prompt, prompt
        if not NOCLIP:
            sh = [[s + T, e + T] for s, e in c["ref_spans"]]
            k["extra_conditionings"] = qe.reference_conditionings(c["refs"], sh, RL, qe.icl_metadata(CKPT))
            if not _shown:
                _shown.append(1)
                x = k["extra_conditionings"][0]
                print("[icl] metadata", qe.icl_metadata(CKPT), "| clip", c["refs"], "span", c["ref_spans"], "->", sh,
                      "|", {a: (tuple(v.shape) if hasattr(v, "shape") else v) for a, v in vars(x).items()}, flush=True)
    return _gen(pipe, prompt, cond_png, cond_idx, spans, labels, nf, stem, seed, **k)

REFDROP = os.environ.get("REFDROP") == "1"  # background token drop on the in-context clip only, generated video keeps every token
if REFDROP:
    import torch  # noqa: E402
    from ltx_pipelines import distilled  # noqa: E402
    from ltx_trainer import bg_tokens as bt  # noqa: E402
    _RD = {"cfg": bt.sampling_config(qe.checkpoint_metadata(CKPT)), "grid": None, "ref_frames": None, "shown": 0}

    class _RefOnlyDrop(bt.TokenDropDenoiser):
        """Every target / keyframe token stays; each appended in-context clip keeps its own foreground (training's
        rule for reference blocks, segment_keep). The reference blocks are the last sum(ref_frames) * hw tokens."""
        def _plan(self, state):
            b, n, _ = state.latent.shape; f, h, w = self.target_grid; hw = h * w
            clean = state.denoise_mask[..., 0] <= 0
            keep = torch.ones(b, n, dtype=torch.bool, device=state.latent.device); scores = torch.zeros(b, n, device=state.latent.device)
            nref = sum(self.ref_frames or []) * hw; pos = n - nref
            assert nref and pos >= f * hw and bool(clean[:, pos:].all()), (n, f * hw, nref)
            self._reference_tail(state, pos, keep, scores, clean)
            self.keep_idx = bt.select_tokens(keep, scores, self.cfg.min_keep_frac); self.fill = None
            self.stats.update({"tokens": n, "kept": int(self.keep_idx.shape[1]), "ref_tokens": nref, "ref_kept": int(keep[0, pos:].sum()), "rule": "reference_only"})
            if _RD["shown"] < 3:
                _RD["shown"] += 1; print("[refdrop]", self.stats, "target tokens", pos, flush=True)

    distilled.SimpleDenoiser = lambda v, a: _RefOnlyDrop(v, a, _RD["cfg"], _RD["grid"], None, _RD["ref_frames"])
    _gen_rd = _generate

    def _generate(pipe, prompt, cond_png, cond_idx, spans, labels, nf, stem, seed, **k):  # noqa: F811
        c = SPEC[Path(stem).name]
        if c.get("icl") and not NOCLIP:
            x = torch.load(RL / c["refs"][0], map_location="cpu", weights_only=True)["latents"]
            drop_first = qe.icl_metadata(CKPT).get("in_context_drop_first_latent", "True") == "True"
            _RD["grid"] = ((nf - 1) // 8 + 1, 16, 16); _RD["ref_frames"] = [x.shape[1] - int(drop_first)]
        return _gen_rd(pipe, prompt, cond_png, cond_idx, spans, labels, nf, stem, seed, **k)

sp.build_spots_prompt, lp.custom_clips, sg.generate = _prompt, _custom, _generate
print(f"[icl] T={T} noclip={NOCLIP} {sum(bool(c.get('icl')) for c in SPEC.values())}/{len(SPEC)} in-context clips", flush=True)
import runpy  # noqa: E402
sys.argv[0] = str(Path(__file__).with_name("lp_extra_kf.py"))
runpy.run_path(sys.argv[0], run_name="__main__")
