"""SHuBERT features of the glossing windows, stored like glossing_features.py's stores (train_native_readouts.py reads them).

Per window, the official SHuBERT preprocessing (shubert/extract.py):
the cut-out's 41 real frames (every 2nd of the 81 BiT frames), area-resized to 384² (no more detail than V-JEPA 2.1
gets), YOLO signer crop, MediaPipe, face / hand crops, fine-tuned DINOv2, body points, then SHuBERT over the whole
window; stored: every layer's residual stream [12, 41, 1, 1, 768] fp16. Runs in the shubert env; shards are claimed
with an exclusive lock file, so any number of workers can share one store. Resumes from done masks.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path

import torch  # before decord / MediaPipe (CUDA init order, extract.py)
import cv2
import numpy as np

CODE = Path(__file__).resolve().parent / "shubert"
REPO = Path("third_party/SHuBERT")
CK = Path("checkpoints/shubert")
for p in (CODE, REPO / "dataset", REPO / "features", REPO / "fairseq", Path("signfuse/src")):
    sys.path.insert(0, str(p))
CUTOUTS = Path("data/cutouts")
LAYERS, TOKENS, DIM, SIZE = 12, 41, 768, 384


def read_windows(set_dir: Path, splits: list[str], subset: str) -> list[dict]:
    """glossing_features.read_windows: same rows, same order."""
    rows = []
    for split in splits:
        with (set_dir / f"{split}.jsonl").open() as f:
            part = [json.loads(line) for line in f if line.strip()]
        rows += sorted((dict(r, split=split) for r in part), key=lambda r: r["path"])
    return [r for r in rows if "gloss200" in r] if subset == "gloss200" else rows


def real_frames(rel: str) -> np.ndarray:
    from signfuse.preprocessing.arrays import load_video, load_zst  # noqa: PLC0415
    from signfuse.preprocessing.cache import find_cutout  # noqa: PLC0415

    vid, name = rel.split("/")
    for ds in ("bobsl", "bsldict", "youtube_bsl", "youtube_asl"):
        hit = find_cutout(CUTOUTS, ds, vid, name.removesuffix(".pt"))
        if hit is not None:
            break
    else:
        raise FileNotFoundError(rel)
    arr = (load_video(hit)[0] if hit.name.endswith(".mkv") else load_zst(hit))[:81]
    if len(arr) != 81:
        raise ValueError(f"{rel}: {len(arr)} frames")
    return np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in arr[::2]])


def inputs(frames: np.ndarray, sid: str, dets, dino, work: Path) -> tuple[dict, np.ndarray]:  # noqa: ANN001
    """extract.process on given frames: the official steps 1-5, file in -> file out."""
    import body_features  # noqa: PLC0415
    import clips_bbox  # noqa: PLC0415
    import crop_face  # noqa: PLC0415
    import crop_hands  # noqa: PLC0415
    import dinov2_features  # noqa: PLC0415
    import kpe_mediapipe  # noqa: PLC0415
    import mediapipe as mp  # noqa: PLC0415
    from extract import detection_flags, write_lossless  # noqa: PLC0415

    for p in work.iterdir():
        if p.is_file():
            p.unlink()
    problem = work / "problem.txt"
    problem.touch()
    src, crop = work / f"{sid}.mkv", work / f"{sid}.mp4"
    write_lossless(list(frames), src)
    with contextlib.redirect_stdout(io.StringIO()):
        clips_bbox.crop_clip(str(src), str(problem), str(crop), str(CK / "yolo/yolov8n.pt"))
    if not crop.exists():
        raise RuntimeError(f"crop_clip failed: {problem.read_text()[-500:]!r}")
    cap = cv2.VideoCapture(str(crop))
    cw, ch = int(cap.get(3)), int(cap.get(4))
    cap.release()
    kpe_mediapipe.face_detector, kpe_mediapipe.hand_detector = dets
    kpe_mediapipe.mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.1)
    d = {k: work / k for k in ("pose", "stats", "face", "hand", "body", "emb")}
    for v in d.values():
        v.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        kpe_mediapipe.video_holistic(str(crop), str(problem), d["pose"], d["stats"])
    kpe_mediapipe.mp_holistic.close()
    pose_json = d["pose"] / f"{sid}_pose.json"
    crop_face.video_holistic(str(crop), str(d["face"]), str(problem), str(d["pose"]))
    crop_hands.video_holistic(str(crop), str(d["hand"]), str(problem), str(d["pose"]))
    body_features.keypoints_to_numpy(pose_json, d["body"])
    feats = {"body": np.load(d["body"] / f"{sid}_pose.npy")}
    for key, vid, model in (("face", d["face"] / f"{sid}_face.mp4", dino["face"]),
                            ("left_hand", d["hand"] / f"{sid}_hand1.mp4", dino["hand"]),
                            ("right_hand", d["hand"] / f"{sid}_hand2.mp4", dino["hand"])):  # fmt: skip
        dinov2_features.model = model
        with contextlib.redirect_stdout(io.StringIO()):
            dinov2_features.video_to_embeddings(str(vid), str(d["emb"]), None, batch_size=512)
        feats[key] = np.load(d["emb"] / f"{vid.stem}.npy")
    flags = detection_flags(pose_json, (ch, cw, 3))
    for v in d.values():
        for p in v.iterdir():
            p.unlink()
    return feats, flags


@torch.no_grad()
def layers(model, feats: dict) -> np.ndarray:  # noqa: ANN001
    """shubert_run.forward over the whole window: every layer's residual stream [12, T, 768]."""
    if feats["body"].ndim != 2:
        feats["body"] = feats["body"].reshape(len(feats["body"]), -1)
    lens = {k: len(v) for k, v in feats.items()}
    if set(lens.values()) != {TOKENS}:
        raise ValueError(f"lengths {lens}")
    t = {k: torch.from_numpy(np.asarray(v)).float().cuda() for k, v in feats.items()}
    src = [{"face": t["face"], "left_hand": t["left_hand"], "right_hand": t["right_hand"], "body_posture": t["body"],
            **{f"label_{k}": torch.zeros((TOKENS, 1)).cuda() for k in ("face", "left_hand", "right_hand", "body_posture")}}]  # fmt: skip
    res = model.extract_features(src, padding_mask=None, kmeans_labels=None, mask=False)
    return torch.stack([lr[0].squeeze(1) for lr in res["layer_results"]]).cpu().numpy()


def shards(args: argparse.Namespace) -> list[tuple[Path, list[dict]]]:
    out = []
    for name, splits, subset, n in (("train-val", ["train", "val"], "all", args.num_shards),
                                    ("test", ["test"], args.test_subset, args.test_shards)):  # fmt: skip
        rows = read_windows(args.set_dir, splits, subset)
        for k in range(n):
            tag = "_g200" if subset == "gloss200" else ""
            stem = args.store / "generic" / f"{name}_shard_{k:03d}_of_{n:03d}{tag}"
            out.append((stem, rows[len(rows) * k // n : len(rows) * (k + 1) // n]))
    return out


def claim(stem: Path, stale_s: float) -> bool:
    lock = stem.with_suffix(".claim")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        done = stem.with_suffix(".done.npy")
        newest = max(lock.stat().st_mtime, done.stat().st_mtime if done.exists() else 0)
        if time.time() - newest < stale_s:
            return False
        lock.unlink(missing_ok=True)  # a dead worker's shard
        return claim(stem, stale_s)
    os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
    os.close(fd)
    return True


def run_shard(stem: Path, rows: list[dict], model, dets, dino, work: Path) -> None:  # noqa: ANN001
    npy, done_path = stem.with_suffix(".npy"), stem.with_suffix(".done.npy")
    shape = (len(rows), LAYERS, TOKENS, 1, 1, DIM)
    if not npy.exists():
        np.lib.format.open_memmap(npy, mode="w+", dtype=np.float16, shape=shape).flush()
        meta = {"paths": [r["path"] for r in rows], "shape": list(shape), "caption": "generic",
                "splits": [r["split"] for r in rows], "backbone": "shubert", "layers": list(range(1, LAYERS + 1)),
                "input": f"41 real frames, {SIZE}^2"}  # fmt: skip
        stem.with_suffix(".json").write_text(json.dumps(meta))
    done = np.load(done_path) if done_path.exists() else np.zeros(len(rows), bool)
    mm = np.load(npy, mmap_mode="r+")
    flags_path = stem.with_suffix(".flags.npz")
    flags = dict(np.load(flags_path)) if flags_path.exists() else {}
    failed, t0, n, streak = [], time.time(), 0, []
    for i, r in enumerate(rows):
        if done[i]:
            continue
        for attempt in (0, 1):  # one retry; a window failing twice is stored as zeros and listed
            try:
                feats, fl = inputs(real_frames(r["path"]), f"w{i}", dets, dino, work)
                mm[i] = layers(model, feats)[:, :, None, None].astype(np.float16)
                flags[str(i)], streak = fl, []
                break
            except Exception:  # noqa: BLE001
                err = traceback.format_exc(limit=3)
        else:
            streak.append(i)
            if len(streak) >= 5:  # a broken host, not bad windows: leave the rows undone for another worker
                done[streak] = False
                np.save(done_path.with_suffix(".tmp.npy"), done)
                done_path.with_suffix(".tmp.npy").replace(done_path)
                raise SystemExit(f"{socket.gethostname()}: 5 windows in a row failed, last: {err}")
            failed.append({"path": r["path"], "row": i, "error": err, "host": socket.gethostname()})
            mm[i] = 0
        done[i], n = True, n + 1
        if n % 20 == 0 or i == len(rows) - 1:
            mm.flush()
            np.save(done_path.with_suffix(".tmp.npy"), done)
            done_path.with_suffix(".tmp.npy").replace(done_path)
            np.savez(flags_path, **flags)
            print(f"{stem.name}: {int(done.sum())}/{len(rows)} {(time.time() - t0) / n:.1f} s/window", flush=True)
    if failed:
        old = json.loads(stem.with_suffix(".failed.json").read_text()) if stem.with_suffix(".failed.json").exists() else []
        stem.with_suffix(".failed.json").write_text(json.dumps(old + failed))
    mm.flush()
    np.save(done_path.with_suffix(".tmp.npy"), done)
    done_path.with_suffix(".tmp.npy").replace(done_path)
    np.savez(flags_path, **flags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--num-shards", type=int, default=96)
    ap.add_argument("--test-shards", type=int, default=16)
    ap.add_argument("--test-subset", choices=("gloss200", "all"), default="gloss200",
                    help="all: every test window of --set-dir (e.g. glossing_v1_extra3200, no gloss200 targets)")
    ap.add_argument("--only", default=None, help="comma-separated shard stems (smoke tests)")
    ap.add_argument("--limit", type=int, default=None, help="rows per shard (smoke tests)")
    ap.add_argument("--stale-min", type=float, default=30.0)
    args = ap.parse_args()
    (args.store / "generic").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(CK / "torch_home"))
    torch.zeros(1).cuda()  # CUDA before MediaPipe (segfault otherwise)
    import dinov2_features  # noqa: PLC0415
    from examples.shubert.models.shubert import SHubertConfig, SHubertModel  # noqa: PLC0415
    from mediapipe.tasks import python as mpp  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    model = SHubertModel(SHubertConfig())
    r = model.load_state_dict(torch.load(CK / "SHuBERT_ckpts/checkpoint_836_400000.pt", map_location="cpu")["model"], strict=False)
    assert not r.missing_keys and not r.unexpected_keys, r
    model = model.eval().cuda()
    with contextlib.redirect_stdout(io.StringIO()):
        dino = {"face": dinov2_features.get_dino_finetuned_downloaded(str(CK / "SHuBERT_ckpts/face_dinov2_checkpoint.pth")).eval(),
                "hand": dinov2_features.get_dino_finetuned_downloaded(str(CK / "SHuBERT_ckpts/hands_dinov2_checkpoint.pth")).eval()}  # fmt: skip
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(CK / "mediapipe/face_landmarker.task")),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=6))  # fmt: skip
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(CK / "mediapipe/hand_landmarker.task")),
        num_hands=6, min_hand_detection_confidence=0.05))  # fmt: skip
    work = Path(tempfile.mkdtemp(prefix="shubgl_", dir=os.environ.get("TMPDIR", "/tmp")))
    only = set(args.only.split(",")) if args.only else None
    for stem, rows in shards(args):
        if only is not None and stem.name not in only:
            continue
        done = stem.with_suffix(".done.npy")
        if done.exists() and np.load(done).all():
            continue
        if not claim(stem, args.stale_min * 60):
            continue
        try:
            run_shard(stem, rows[: args.limit], model, (face, hand), dino, work)
        finally:
            stem.with_suffix(".claim").unlink(missing_ok=True)
    print("SHUBERT_GLOSSING_DONE", flush=True)


if __name__ == "__main__":
    main()
