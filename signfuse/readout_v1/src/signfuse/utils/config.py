from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from .paths import resolve_path


CONFIGS_DIR_KEY = "_configs_dir"


def load_config(path: str | Path, configs_dir: str | Path | None = None) -> DictConfig:
    path = Path(path)
    if not path.exists():  # `--config configs/...` works from any cwd, not just the repo root
        path = resolve_path(path)
    if configs_dir is None:
        configs_dir = _find_configs_root(path)
    cfg = _load_with_includes(path, Path(configs_dir))
    cfg[CONFIGS_DIR_KEY] = str(configs_dir)
    return cfg


def parse_cli(description: str = "") -> tuple[DictConfig, list[str]]:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--configs-dir", type=str, default=None)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg = load_config(args.config, configs_dir=args.configs_dir)
    overrides = [o for o in args.overrides if o and not o.startswith("--")]
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    return cfg, overrides


def save_config(cfg: DictConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path))


def _find_configs_root(start: Path) -> Path:
    for parent in [start, *start.resolve().parents]:
        if parent.name == "configs":
            return parent
        if (parent / "configs").is_dir():
            return parent / "configs"
    raise FileNotFoundError(f"could not locate a 'configs' directory from {start}")


def _load_with_includes(path: Path, configs_dir: Path) -> DictConfig:
    raw = OmegaConf.load(str(path))
    includes = raw.pop("includes", []) if isinstance(raw, DictConfig) else []
    merged: DictConfig = OmegaConf.create({})
    for inc in includes:
        merged = OmegaConf.merge(merged, _load_with_includes(configs_dir / inc, configs_dir))
    merged = OmegaConf.merge(merged, raw)
    return _resolve_from(merged, configs_dir)


def _resolve_from(node: Any, configs_dir: Path) -> Any:
    if isinstance(node, DictConfig):
        if "_from" in node:
            sub_path = configs_dir / node.pop("_from")
            base = _load_with_includes(sub_path, configs_dir)
            return OmegaConf.merge(base, node)
        for k in list(node.keys()):
            node[k] = _resolve_from(node[k], configs_dir)
        return node
    from omegaconf import ListConfig
    if isinstance(node, ListConfig):
        for i in range(len(node)):
            node[i] = _resolve_from(node[i], configs_dir)
        return node
    return node


def build_run_name(cfg: DictConfig) -> str:
    parts: list[str] = []

    if "data" in cfg:
        d = cfg.data
        if "mixture" in d:
            names = [s.get("name", "?") for s in d.mixture]
            parts.append("mix_" + "_".join(names))
        elif "name" in d:
            parts.append(str(d.name))

    if "model" in cfg:
        variant = cfg.model.get("variant", "")
        parts.append(variant.replace(".", "").replace("-", "_").lower())

    if "train" in cfg:
        t = cfg.train
        lr = float(t.get("lr", 0))
        parts.append(f"lr{lr:.0e}".replace("+", "").replace("-0", "-"))
        bs = int(t.get("batch_size", 1)) * int(t.get("grad_accum", 1))
        parts.append(f"bs{bs}")
        lora = t.get("lora", None)
        if lora and lora.get("enabled", False):
            parts.append(f"lora_r{int(lora.r)}")
        if t.get("gradient_checkpointing", False):
            parts.append("gc")

    if "data" in cfg:
        d = cfg.data
        clip = d.get("clip", None)
        if clip is None and "mixture" in d:
            clip = d.mixture[0].get("dataset", {}).get("clip", None)
        if clip:
            parts.append(f"{clip.get('num_frames', '?')}f")
            res = clip.get("resolution", None)
            if res:
                parts.append(f"{res[0]}px")

    tag = cfg.get("tag", None)
    if tag:
        parts.append(str(tag))

    parts.append(datetime.now().strftime("%m%d_%H%M"))

    return "_".join(parts) if parts else "run"
