"""Render a spec with one of the paper's four inference settings: the exact script, environment and flags behind its videos.

    python inference/orlando.py reference_image --spec examples/reference_image.json --out outputs/demo
    python inference/orlando.py long_form --spec examples/long_form.json --out outputs/long

A spec is a JSON list of videos. Each needs ``name``, ``language`` (bsl | asl) and ``glosses`` (words of
``checkpoints/orlando/vocab/<language>.json``), plus ``cond_image`` except in caption_only. Everything else has a
default (``complete``); a field given in the spec is never changed, except that vocabulary words are put in lower case, as in the
training captions. The completed spec is saved as ``<out>/spec.json``.

``--res 1024`` renders at twice the paper's size, as most videos on the project page. ``--meshes`` also decodes the signer's body and hands from the last denoising step (Appendix G.3) and draws them: next to
each video, ``<name>.pose.pt`` (rotations, shape, 2D joints per frame) and ``<name>_mesh.mp4``.

Settings are ``configs/inference/<mode>.yaml``. Anything after ``--`` goes to the render script unchanged.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODES = sorted(p.stem for p in (ROOT / "configs/inference").glob("*.yaml"))
VOCAB = ROOT / "checkpoints/orlando/vocab"
MESH_FILES = {  # what --meshes needs, and where it comes from
    "checkpoints/orlando/readout/pose_laststep/pca.pt": "our weights",
    "checkpoints/orlando/readout/pose_laststep/models.pt": "our weights",
    "checkpoints/models/mano/MANO_RIGHT.pkl": "https://mano.is.tue.mpg.de",
    "checkpoints/models/smplx/SMPLX_NEUTRAL.npz": "https://smpl-x.is.tue.mpg.de",
}
HIRES_STRENGTH = "0.75"  # adapter strength at 1024, trained and run at 1 for 512
START, TAIL = 4, 4  # first sign's first frame; frames after the last sign, as in the paper's long videos


def complete(video: dict, defaults: dict, vocab: dict, mode: str) -> dict:
    """``video`` with every missing field filled: the setting's defaults, seeds 0, silent mouthing of each gloss during its
    span, and for long_form the signs back to back at their typical length and the shortest video that holds them."""
    v = {"seed": 0, "prompt_seed": 0, "mouth": "span", **defaults, **video}
    refs = v.get("refs") or [None] * len(v["glosses"])
    if not v.get("captions"):
        v["glosses"] = [g.lower() if g.lower() in vocab and not r else g for g, r in zip(v["glosses"], refs, strict=True)]
    if not v.get("refs") and not v.get("captions"):  # signs given by a clip or an explicit caption word need no entry
        for g in v["glosses"]:
            if g not in vocab:
                near = difflib.get_close_matches(g.lower(), vocab, 5)
                raise SystemExit(f"{v['name']}: '{g}' is not in the vocabulary" + (f"; close: {', '.join(near).upper()}" if near else ""))
    if v.get("refs"):
        if "spans" not in v:
            raise SystemExit(f"{v['name']}: a sign given by an in-context clip needs its 'spans'")
        v.setdefault("ref_spans", [s for s, r in zip(v["spans"], v["refs"], strict=True) if r])
    if mode == "long_form":
        if "spans" not in v:
            v["spans"], t = [], START
            for g in v["glosses"]:
                v["spans"].append([t, t + vocab[g]["span_len"] - 1])
                t += vocab[g]["span_len"]
        v.setdefault("arms", [f"L{(v['spans'][-1][1] + TAIL + 7) // 8 * 8 + 1}_win_loccap"])
    return v


def command(args: argparse.Namespace, extra: list[str], language: str) -> tuple[list[str], dict[str, str]]:
    cfg = yaml.safe_load((ROOT / "configs/inference" / f"{args.mode}.yaml").read_text())
    env = {**os.environ, **{k: str(v[language] if isinstance(v, dict) else v) for k, v in (cfg.get("env") or {}).items()}}
    src = [ROOT / "packages/ltx-trainer/src", ROOT / "packages/ltx-core/src", ROOT / "packages/ltx-pipelines/src", ROOT / "signfuse/src"]
    env["PYTHONPATH"] = os.pathsep.join([*map(str, src), *filter(None, [os.environ.get("PYTHONPATH")])])
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("LTX_CKPT_DIR", str(ROOT / "checkpoints/LTX-2.5"))
    if args.ref_root is not None:
        env["REF_ROOT"] = str(args.ref_root.resolve())
    cmd = [sys.executable, str(ROOT / cfg["script"]), "render", str(args.ckpt), "--custom", str(args.completed),
           "--vocab-json", str(args.vocab), "--out", str(args.out), *cfg["args"]]
    if args.language:
        cmd += ["--language", args.language]
    if args.ref_root is not None and args.mode in ("in_context", "long_form"):  # length_probe needs it for spec "refs" since 91cb151; lp_icl then sets the same clips itself
        cmd += ["--ref-root", str(args.ref_root)]
    if args.res != 512:
        if not args.meshes:  # as the project page was rendered; the pose decoder reads inside the blocks
            env.setdefault("LTX_COMPILE", "1")
        cmd += ["--res", str(args.res), "--lora-strength", HIRES_STRENGTH, "--stat-layers", "-1"]  # no attention statistics, to fit in 48 GB
    if args.meshes:
        cmd += ["--pose-head", "laststep"]
    return cmd + extra, env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mode", choices=MODES)
    p.add_argument("--spec", type=Path, required=True, help="JSON list of videos (glosses, spans, captions, cond_image, seed)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints/orlando/generation/orlando_v1.0.safetensors")
    p.add_argument("--vocab", type=Path, default=None, help="default: checkpoints/orlando/vocab/<the spec's language>.json")
    p.add_argument("--language", choices=["bsl", "asl"], default=None, help="default: the spec's own 'language'")
    p.add_argument("--ref-root", type=Path, default=None, help="in-context clip store (in_context, long_form)")
    p.add_argument("--only", nargs="+", metavar="NAME", help="render only these videos of the spec")
    p.add_argument("--res", type=int, choices=[512, 1024], default=512, help="512: the paper; 1024: the project page's videos")
    p.add_argument("--meshes", action="store_true", help="also body and hand meshes, from the same generation")
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    args = p.parse_args(argv[: argv.index("--")] if "--" in argv else argv)
    if args.meshes:
        if args.mode == "caption_only":
            raise SystemExit("--meshes: not with caption_only, which leaves out the background tokens the pose decoder reads")
        missing = [f"  {f}  ({src})" for f, src in MESH_FILES.items() if not (ROOT / f).is_file()]
        if missing:
            raise SystemExit("--meshes needs these files:\n" + "\n".join(missing))
        import pyrender  # noqa: F401, PLC0415  fail before the render, not after it
    videos = json.loads(args.spec.read_text())
    videos = videos if isinstance(videos, list) else [videos]
    if args.only:
        unknown = set(args.only) - {v["name"] for v in videos}
        if unknown:
            raise SystemExit(f"--only: not in {args.spec}: {', '.join(sorted(unknown))}; it has {', '.join(v['name'] for v in videos)}")
        videos = [v for v in videos if v["name"] in args.only]
    langs = {args.language or v.get("language", "bsl") for v in videos}
    if len(langs) != 1:
        raise SystemExit("one spec holds one language: split it")
    language = langs.pop()
    if args.vocab is None:
        args.vocab = VOCAB / f"{language}.json"
    defaults = yaml.safe_load((ROOT / "configs/inference" / f"{args.mode}.yaml").read_text()).get("spec") or {}
    vocab = {g.lower(): x for g, x in json.loads(args.vocab.read_text()).items()}  # the files list the words in capitals
    args.out.mkdir(parents=True, exist_ok=True)
    args.vocab = args.out / "vocab.json"
    args.vocab.write_text(json.dumps(vocab))
    args.completed = args.out / "spec.json"
    args.completed.write_text(json.dumps([complete(v, defaults, vocab, args.mode) for v in videos], indent=1))
    cmd, env = command(args, extra, language)
    shown = {k: env[k] for k in sorted(env) if env.get(k) != os.environ.get(k)}
    print(" ".join(f"{k}={v}" for k, v in shown.items()), " ".join(cmd), flush=True)
    if not args.dry_run:
        code = subprocess.call(cmd, env=env, cwd=ROOT)
        if args.meshes and code == 0:
            code = subprocess.call([sys.executable, str(ROOT / "inference/render_meshes.py"), str(args.out)], env=env, cwd=ROOT)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
