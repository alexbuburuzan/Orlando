"""SHuBERT input features for a list of videos, through the official SHuBERT preprocessing code.

Per video (all steps call the functions in third_party/SHuBERT unchanged, file in -> file out, as their scripts do):
  0. frames -> real speed: generated / real cut-outs (2x slow motion, 81 frames) keep every 2nd frame (41);
     dictionary videos keep their native frames (all 25 fps but a few SignBank files). Written losslessly
     (libx264rgb -qp 0) so step 1 sees exactly these frames.            [ours: decimation only]
  1. dataset/clips_bbox.py crop_clip: YOLOv8n person boxes, one static signer box per clip (+30 % left/right,
     +1 % top/bottom), written MP4V at native pixels.
  2. dataset/kpe_mediapipe.py video_holistic: MediaPipe Holistic (pose, min_det 0.1) + FaceLandmarker
     (num_faces 6) + HandLandmarker (num_hands 6, min_det 0.05) per frame -> pose json.
  3. dataset/crop_face.py / crop_hands.py video_holistic: eyes+mouth on grey / 1.5x square hand boxes matched to
     the pose wrists, resized to 224x224 (INTER_AREA), MP4V.
  4. features/body_features.py keypoints_to_numpy: 7 upper-body pose points normalised to the signing space (14-d).
  5. features/dinov2_features.py video_to_embeddings: finetuned DINOv2 ViT-S/14-reg (face / hands) CLS, 384-d.
One Holistic instance per video (their script keeps one across videos, so tracking state leaked between clips).
Output: feats/<id>.npz (face, left_hand, right_hand, body, per-frame detection flags) + crops + gzipped pose json.

    python extract.py --shard k/n   (CUDA_VISIBLE_DEVICES picks the GPU)
"""
import argparse, contextlib, gzip, io, json, os, shutil, subprocess, sys, tempfile, time, traceback
from pathlib import Path

os.environ.setdefault("YOLO_VERBOSE", "False")
import torch  # must come before decord (CUDA init segfaults otherwise)
import numpy as np
import cv2
import decord

REPO = Path("third_party/SHuBERT")
sys.path.insert(0, str(REPO / "dataset"))
sys.path.insert(0, str(REPO / "features"))
CK = Path("checkpoints/shubert")
OUT = Path("outputs/shubert")


def safe_id(i):
    return i.replace("/", "__")


def write_lossless(frames, path, fps=25):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264rgb", "-qp", "0", "-preset", "ultrafast", str(path)],
                         stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(np.stack(frames)).tobytes())
    p.stdin.close()
    assert p.wait() == 0


def detection_flags(pose_json, shape):
    """Per frame: pose, face (any), hands (count), left / right hand matched to the pose wrist (crop_hands rule)."""
    import crop_hands
    d = json.load(open(pose_json))
    rows = []
    for i in range(len(d)):
        r = d[str(i)]
        if r is None:
            rows.append((0, 0, 0, 0, 0, 0, 0)); continue
        pose = r["pose_landmarks"] is not None
        face = r["face_landmarks"] is not None
        nh = len(r["hand_landmarks"]) if r["hand_landmarks"] else 0
        lh = rh = None
        if pose:
            lh, rh = crop_hands.select_hands(r["pose_landmarks"][0], r["hand_landmarks"], shape)
        sz_l = crop_hands.get_bounding_box(lh, shape, 1.5)[2] if lh is not None else 0
        sz_r = crop_hands.get_bounding_box(rh, shape, 1.5)[2] if rh is not None else 0
        rows.append((int(pose), int(face), nh, int(lh is not None), int(rh is not None), sz_l, sz_r))
    return np.array(rows, dtype=np.int32)


def process(job, dets, dino, work, keep_json=True):
    import clips_bbox, kpe_mediapipe, crop_face, crop_hands, body_features, dinov2_features
    import mediapipe as mp
    sid = safe_id(job["id"])
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    problem = work / "problem.txt"; problem.touch()
    vr = decord.VideoReader(job["path"])
    n_src = len(vr)
    idx = list(range(min(n_src, job.get("max_frames", n_src))))[:: job["stride"]]
    if job["kind"] == "dict" and job["stride"] == 1:
        src = job["path"]  # native file straight into crop_clip, as the official pipeline
    else:
        frames = [f for f in vr.get_batch(idx).asnumpy()]
        src = work / f"{sid}.mkv"
        write_lossless(frames, src)
    del vr
    crop = work / f"{sid}.mp4"
    with contextlib.redirect_stdout(io.StringIO()):
        clips_bbox.crop_clip(str(src), str(problem), str(crop), str(CK / "yolo/yolov8n.pt"))
    if not crop.exists():
        raise RuntimeError("crop_clip failed")
    cap = cv2.VideoCapture(str(crop)); cw, ch = int(cap.get(3)), int(cap.get(4)); cap.release()
    # 2. MediaPipe (fresh Holistic per video)
    kpe_mediapipe.face_detector, kpe_mediapipe.hand_detector = dets
    kpe_mediapipe.mp_holistic = mp.solutions.holistic.Holistic(min_detection_confidence=0.1)
    pose_dir = work / "pose"; stats_dir = work / "stats"; pose_dir.mkdir(exist_ok=True); stats_dir.mkdir(exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        kpe_mediapipe.video_holistic(str(crop), str(problem), pose_dir, stats_dir)
    kpe_mediapipe.mp_holistic.close()
    pose_json = pose_dir / f"{sid}_pose.json"
    # 3. crops
    face_dir = work / "face"; hand_dir = work / "hand"
    face_dir.mkdir(exist_ok=True); hand_dir.mkdir(exist_ok=True)
    crop_face.video_holistic(str(crop), str(face_dir), str(problem), str(pose_dir))
    crop_hands.video_holistic(str(crop), str(hand_dir), str(problem), str(pose_dir))
    # 4. body
    body_dir = work / "body"; body_dir.mkdir(exist_ok=True)
    body_features.keypoints_to_numpy(pose_json, body_dir)
    body = np.load(body_dir / f"{sid}_pose.npy")
    # 5. DINOv2
    emb_dir = work / "emb"; emb_dir.mkdir(exist_ok=True)
    feats = {}
    for key, vid, model in (("face", face_dir / f"{sid}_face.mp4", dino["face"]),
                            ("left_hand", hand_dir / f"{sid}_hand1.mp4", dino["hand"]),
                            ("right_hand", hand_dir / f"{sid}_hand2.mp4", dino["hand"])):
        dinov2_features.model = model
        dinov2_features.video_to_embeddings(str(vid), str(emb_dir), None, batch_size=512)
        feats[key] = np.load(emb_dir / f"{vid.stem}.npy")
    flags = detection_flags(pose_json, (ch, cw, 3))
    T = len(idx) if src != job["path"] else n_src
    lens = {k: len(v) for k, v in feats.items()} | {"body": len(body), "flags": len(flags), "frames": T}
    np.savez(OUT / "feats" / f"{sid}.npz", body=body.astype(np.float32), crop_wh=np.array([cw, ch]),
             flags=flags, lens=json.dumps(lens), **{k: v.astype(np.float32) for k, v in feats.items()})
    cdir = OUT / "crops"; cdir.mkdir(exist_ok=True)
    shutil.copy(face_dir / f"{sid}_face.mp4", cdir / f"{sid}_face.mp4")
    shutil.copy(hand_dir / f"{sid}_hand1.mp4", cdir / f"{sid}_hand1.mp4")
    shutil.copy(hand_dir / f"{sid}_hand2.mp4", cdir / f"{sid}_hand2.mp4")
    if keep_json:
        pdir = OUT / "pose"; pdir.mkdir(exist_ok=True)
        with open(pose_json, "rb") as f, gzip.open(pdir / f"{sid}_pose.json.gz", "wb") as g:
            shutil.copyfileobj(f, g)
        shutil.copy(crop, pdir / f"{sid}_signercrop.mp4")
    for p in work.iterdir():
        if p.is_file() and p.name != "problem.txt":
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    return lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(OUT / "jobs.json"))
    ap.add_argument("--ids", default=None, help="file with job ids to run (default: all)")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    import torch
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    import dinov2_features
    jobs = json.load(open(args.jobs))
    if args.ids:
        want = [l.strip() for l in open(args.ids) if l.strip()]
        by = {j["id"]: j for j in jobs}
        jobs = [by[i] for i in want]
    k, n = map(int, args.shard.split("/"))
    jobs = jobs[k::n]
    (OUT / "feats").mkdir(exist_ok=True)
    todo = [j for j in jobs if not (OUT / "feats" / f"{safe_id(j['id'])}.npz").exists()]
    print(f"shard {k}/{n}: {len(todo)}/{len(jobs)} to do", flush=True)
    if not todo:
        return
    torch.zeros(1).cuda()  # CUDA must initialise before MediaPipe (segfault otherwise)
    with contextlib.redirect_stdout(io.StringIO()):
        dino = {"face": dinov2_features.get_dino_finetuned_downloaded(str(CK / "SHuBERT_ckpts/face_dinov2_checkpoint.pth")).eval(),
                "hand": dinov2_features.get_dino_finetuned_downloaded(str(CK / "SHuBERT_ckpts/hands_dinov2_checkpoint.pth")).eval()}
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(CK / "mediapipe/face_landmarker.task")),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=6))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(CK / "mediapipe/hand_landmarker.task")),
        num_hands=6, min_hand_detection_confidence=0.05))
    work = Path(tempfile.mkdtemp(prefix=f"shub{k}_", dir="/tmp"))
    t0 = time.time()
    errf = OUT / "logs" / f"errors_{k}of{n}.txt"
    for i, j in enumerate(todo):
        try:
            lens = process(j, (face, hand), dino, work)
            bad = len(set(v for kk, v in lens.items()))
            if bad > 1:
                print(f"  LENGTH MISMATCH {j['id']}: {lens}", flush=True)
        except Exception:
            with open(errf, "a") as f:
                f.write(f"{j['id']}\n{traceback.format_exc()}\n")
            print(f"  ERROR {j['id']}", flush=True)
        if i % 10 == 0 or i == len(todo) - 1:
            print(f"[{i + 1}/{len(todo)}] {time.time() - t0:.0f}s {j['id']}", flush=True)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
