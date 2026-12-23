from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Protocol


class LatentStore(Protocol):
    def __contains__(self, key: str) -> bool: ...
    def get(self, key: str) -> Any | None: ...
    def put(self, key: str, value: Any) -> None: ...
    def close(self) -> None: ...
    def __enter__(self): ...
    def __exit__(self, *exc): ...


class LatentLMDB:
    def __init__(self, path: str | Path, readonly: bool = True, map_size: int = 1 << 36):
        import lmdb  # type: ignore

        self.path = Path(path)
        self.readonly = readonly
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._env = lmdb.open(
            str(self.path),
            readonly=readonly,
            lock=not readonly,
            map_size=map_size,
            subdir=False,
            create=not readonly,
        )

    def __contains__(self, key: str) -> bool:
        with self._env.begin() as txn:
            return txn.get(key.encode()) is not None

    def get(self, key: str) -> Any | None:
        with self._env.begin() as txn:
            buf = txn.get(key.encode())
        return pickle.loads(buf) if buf is not None else None

    def put(self, key: str, value: Any) -> None:
        if self.readonly:
            raise RuntimeError("LatentLMDB opened readonly")
        with self._env.begin(write=True) as txn:
            txn.put(key.encode(), pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))

    def close(self) -> None:
        self._env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class LatentDirStore:
    """Disk store laid out as <root>/<video_id>/<clip_id>.npy + .json.

    Keys are relative path stems, so depth is arbitrary — no '/' lands directly under <root>.
    """

    def __init__(self, path: str | Path, readonly: bool = True):
        self.path = Path(path)
        self.readonly = readonly
        if not readonly:
            self.path.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        base = self.path / key
        return base.parent / f"{base.name}.npy", base.parent / f"{base.name}.json"

    def __contains__(self, key: str) -> bool:
        npy, _ = self._paths(key)
        return npy.exists()

    def get(self, key: str) -> Any | None:
        import numpy as np
        import torch

        npy, meta_path = self._paths(key)
        if not npy.exists():
            return None
        latent = torch.from_numpy(np.load(npy))
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return {"latent": latent, **meta}

    def put(self, key: str, value: dict[str, Any]) -> None:
        if self.readonly:
            raise RuntimeError("LatentDirStore opened readonly")
        import numpy as np
        import torch

        npy, meta_path = self._paths(key)
        npy.parent.mkdir(parents=True, exist_ok=True)

        latent = value["latent"]
        if isinstance(latent, torch.Tensor):
            arr = latent.detach().cpu().numpy()
        else:
            arr = np.asarray(latent)

        meta = {k: v for k, v in value.items() if k != "latent"}

        npy_tmp = npy.with_suffix(".npy.tmp")
        json_tmp = meta_path.with_suffix(".json.tmp")
        with open(npy_tmp, "wb") as f:
            np.save(f, arr, allow_pickle=False)
        json_tmp.write_text(json.dumps(meta, separators=(",", ":")))
        os.replace(npy_tmp, npy)
        os.replace(json_tmp, meta_path)

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_latent_store(path: str | Path, readonly: bool = True) -> LatentStore:
    return LatentLMDB(path, readonly=readonly) if str(path).endswith(".lmdb") \
        else LatentDirStore(path, readonly=readonly)
