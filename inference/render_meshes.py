"""Draw the meshes that `orlando.py --meshes` decoded: the generated video | its SMPL-X mesh | the two hands, enlarged.

    python inference/render_meshes.py outputs/reference_image          # every <name>.pose.pt below it -> <name>_mesh.mp4

The mesh is posed by the decoder's body and hand rotations and placed by a weak-perspective camera (one scale per video)
fitted to its 2D joints, as in the paper's figure of hand meshes during generation. Needs a GPU, `pyrender`, and SMPL-X in
checkpoints/models/smplx/ (or SMPLX_DIR).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import av  # noqa: E402
import numpy as np  # noqa: E402
import pyrender  # noqa: E402
import smplx  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

SMPLX_DIR = os.environ.get("SMPLX_DIR", str(Path(__file__).resolve().parents[1] / "checkpoints/models"))
S, FPS, FILL = 512, 25, 0.55
BG, MESH_RGB = (0.95, 0.95, 0.94), (0.42, 0.52, 0.62)
SMPLX_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
UPPER = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]  # the decoder's body_j2d joints
HAND_JOINTS = (20, 21, *range(25, 55))
KNUCKLES = [(1, 5), (4, 9), (7, 17), (10, 13), (13, 1), (3, 7), (6, 11), (15, 3)]  # MANO joint k -> OpenPose index


def rotvec(m: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(Rotation.from_matrix(m.reshape(-1, 3, 3).double().numpy()).as_rotvec()).float().reshape(*m.shape[:-2], 3)


def load_pose(path: Path, head: str = "laststep") -> dict[str, torch.Tensor]:
    """<name>.pose.pt -> SMPL-X parameters. Hand 0 is the left one, stored mirrored (MANO right-hand frame)."""
    p = torch.load(path, map_location="cpu", weights_only=False)["pose"][head]
    body, hand = p["body_rot"].float(), p["hand_rot"].float()  # [T, 22, 3, 3], [T, 2, 16, 3, 3]
    mirror = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    hand_glob = {20: mirror @ hand[:, 0, 0] @ mirror, 21: hand[:, 1, 0]}  # global orientation of the left and right hand
    glob, loc = [], list(body.unbind(1))
    for j in range(22):
        par = SMPLX_PARENTS[j]
        if j in hand_glob:  # SMPL-X wrist = the hand's own orientation, as the training labels were built
            loc[j] = glob[par].transpose(-1, -2) @ hand_glob[j]
        glob.append(loc[j] if par < 0 else glob[par] @ loc[j])
    aa, t = rotvec(torch.stack(loc, 1)), len(body)
    return {"global_orient": aa[:, 0], "body_pose": aa[:, 1:].reshape(t, 63), "betas": p["body_betas"].float().reshape(1, 10).expand(t, 10),
            "left_hand_pose": rotvec(mirror @ hand[:, 0, 1:] @ mirror).reshape(t, 45), "right_hand_pose": rotvec(hand[:, 1, 1:]).reshape(t, 45),
            "body_j2d": p["body_j2d"].float(), "hand_j2d": p["hand_j2d"].float()}


def fit_camera(s: dict, joints: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Weak perspective [T, 3] = scale, x, y (one scale per video, offsets averaged over `smooth` frames) mapping the
    mesh's joints onto the decoder's 2D keypoints (body and knuckles)."""
    src, dst = [joints[:, UPPER]], [s["body_j2d"].numpy()]
    for side, base in ((0, 25), (1, 40)):
        src.append(joints[:, [20 + side] + [base + k - 1 for k, _ in KNUCKLES]])
        dst.append(s["hand_j2d"].numpy()[:, side, [0] + [op for _, op in KNUCKLES]])
    src, dst = np.concatenate(src, 1), np.concatenate(dst, 1)
    n = src.shape[1]
    a = np.zeros((len(src), 2 * n, 3))
    a[:, :n, 0], a[:, :n, 1], a[:, n:, 0], a[:, n:, 2] = src[..., 0], 1, src[..., 1], 1
    b = np.concatenate([dst[..., 0], dst[..., 1]], 1)
    cam = np.stack([np.linalg.lstsq(a[i], b[i], rcond=None)[0] for i in range(len(src))])
    cam[:, 0] = np.median(cam[:, 0])
    c = (dst - src[..., :2] * cam[:, None, :1]).mean(1)
    k = min(smooth, len(c))
    pad = np.concatenate([c[:1].repeat(k // 2, 0), c, c[-1:].repeat(k // 2, 0)])
    cam[:, 1:] = np.stack([np.convolve(pad[:, d], np.ones(k) / k, "valid")[: len(c)] for d in (0, 1)], 1)
    return cam


def draw(gl: pyrender.OffscreenRenderer, verts: np.ndarray, faces: np.ndarray, cam: tuple) -> np.ndarray:
    """One frame through the orthographic camera, on the plain background."""
    sc, cx, cy = cam
    v = verts * sc
    v = np.stack([v[:, 0] + cx - S / 2, S / 2 - (v[:, 1] + cy), -v[:, 2]], 1)  # y-down camera -> pyrender (y up, -z forward)
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=(*MESH_RGB, 1.0), metallicFactor=0.0, roughnessFactor=0.7)
    scene = pyrender.Scene(bg_color=(0, 0, 0, 0), ambient_light=(0.3, 0.3, 0.3))
    scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(v, faces, process=False), material=mat, smooth=True))
    pose = np.eye(4)
    pose[2, 3] = 2000.0
    scene.add(pyrender.OrthographicCamera(xmag=S / 2, ymag=S / 2, znear=1.0, zfar=4000.0), pose=pose)
    for dx, dy, inten in [(0.6, 0.5, 1.6), (-0.6, 0.3, 0.8), (0.0, 0.8, 0.9)]:
        lp = np.eye(4)
        lp[:3, :3] = (trimesh.transformations.rotation_matrix(-np.arctan2(dy, 2.0), [1, 0, 0])[:3, :3]
                      @ trimesh.transformations.rotation_matrix(np.arctan2(dx, 2.0), [0, 1, 0])[:3, :3])
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=inten), pose=lp)
    rgb, depth = gl.render(scene)
    return np.where((depth > 0)[..., None], rgb, np.uint8(np.array(BG) * 255))


def smooth(x: np.ndarray, k: int = 9) -> np.ndarray:
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(x.shape[1])], 1)


def main(root: Path) -> None:
    poses = sorted(root.rglob("*.pose.pt"))
    if not poses:
        raise SystemExit(f"no .pose.pt under {root}: generate with orlando.py --meshes")
    model = smplx.create(SMPLX_DIR, model_type="smplx", gender="neutral", use_pca=False, flat_hand_mean=True, num_betas=10,
                         num_expression_coeffs=50, ext="npz").cuda().eval()
    faces = model.faces
    part = np.isin(model.lbs_weights.argmax(1).cpu().numpy(), HAND_JOINTS)[faces].all(1)
    gl = pyrender.OffscreenRenderer(S, S)  # one context for all videos: a second one fails on some GPUs
    for path in poses:
        name = path.name.removesuffix(".pose.pt")
        s = load_pose(path)
        t = len(s["body_pose"])
        kw = {k: v.cuda() for k, v in s.items() if not k.endswith("j2d")}
        kw |= {k: torch.zeros(t, 3).cuda() for k in ("transl", "jaw_pose", "leye_pose", "reye_pose")} | {"expression": torch.zeros(t, 50).cuda()}
        with torch.no_grad():
            out = model(**kw)
        verts, cam = out.vertices.cpu().numpy(), fit_camera(s, out.joints.cpu().numpy())
        with av.open(str(path.with_name(f"{name}.mp4"))) as c:
            frames = [f.to_image() for f in c.decode(video=0)]
        frames = [np.asarray(f if f.size == (S, S) else f.resize((S, S), Image.BOX)) for f in frames]  # the decoder's 2D is in 512 px
        n = min(len(frames), t)
        hand_v, hand_f = np.unique(faces[part]), faces[part]
        proj = [verts[i][hand_v][:, :2] * cam[i][0] + cam[i][1:] for i in range(n)]
        ext = np.array([float(np.max(p.max(0) - p.min(0))) for p in proj])
        zoom = smooth(np.minimum(FILL * S / np.percentile(ext, 40), 0.9 * S / ext)[:, None], 13)[:, 0]  # both hands stay in view
        ctr = smooth(np.stack([(p.max(0) + p.min(0)) / 2 for p in proj]))
        dst = path.with_name(f"{name}_mesh.mp4")
        with av.open(str(dst), "w") as c:
            st = c.add_stream("libx264", rate=FPS, options={"crf": "18", "preset": "slow"})
            st.width, st.height, st.pix_fmt = 3 * S, S, "yuv420p"
            for i in range(n):
                close = (cam[i][0] * zoom[i], (cam[i][1] - ctr[i][0]) * zoom[i] + S / 2, (cam[i][2] - ctr[i][1]) * zoom[i] + S / 2)
                row = np.concatenate([frames[i], draw(gl, verts[i], faces, cam[i]), draw(gl, verts[i], hand_f, close)], 1)
                c.mux(st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(row), format="rgb24")))
            c.mux(st.encode())
        print(f"{dst}: {n} frames", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
