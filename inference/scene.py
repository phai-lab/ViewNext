"""Scene specs: posed context images plus target cameras, mapped onto the generation canvas.

A spec is a JSON file (image paths are relative to it):

    {
      "convention": "opencv",                 # or "opengl"; camera axes of every c2w (OpenCV: x right, y down, z forward)
      "contexts": [                           # 1-4 posed reference images (the model trained with 1-7 in image mode)
        {"image": "a.jpg", "c2w": 4x4 or 3x4, "K": 3x3, "near_depth": 3.2},   # K in pixels of that image file
        ...
      ],
      "targets": [{"c2w": ..., "K": 3x3, "size": [w, h]}, ...],   # image mode: one novel view each
      "trajectory": [c2w, ...],               # video mode: one pose per frame, or fewer with "keyframes"
      "keyframes": [0, 19, 38],               # frames the trajectory poses sit at (interpolated in between)
      "frames": 39,                           # video length when keyframes are given
      "trajectory_K": 3x3, "trajectory_size": [w, h],
      "caption": "optional scene description",
      "fps": 10
    }

A target without ``K``/``size`` (and a trajectory without ``trajectory_K``) uses the first context's camera.
``near_depth`` is optional: the median scene depth seen by that context camera, in the units of the c2w translations.
All cameras share one world frame. An ``.npz`` with ``c2w`` [M+N, 4, 4] and ``K`` [M+N, 3, 3] (OpenCV, pixels at the
context image size; the first M belong to the context images given on the command line) is also accepted.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from PIL import Image

OPENGL_TO_OPENCV = np.diag([1., -1., -1., 1.])


@dataclass
class View:
    """One camera: c2w (OpenCV, 4x4), pixel intrinsics K and the (w, h) those intrinsics refer to."""
    c2w: np.ndarray
    K: np.ndarray
    size: tuple
    image: Image.Image = None
    near_depth: float = None


@dataclass
class Scene:
    contexts: list
    targets: list = field(default_factory=list)       # image mode
    trajectory: list = field(default_factory=list)    # video mode
    caption: str = None
    fps: float = 10.0


def _pose(matrix, flip):
    pose = np.asarray(matrix, dtype=np.float64)
    if pose.shape == (3, 4):
        pose = np.concatenate([pose, [[0., 0., 0., 1.]]])
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Poses must be finite 3x4 or 4x4 camera-to-world matrices")
    return pose @ flip


def _intrinsics(matrix):
    K = np.asarray(matrix, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must be a finite 3x3 pixel intrinsics matrix with positive focal lengths")
    return K


def load_scene(path, images=None):
    """Read a JSON spec, or an ``.npz`` camera file together with the context ``images`` (paths)."""
    path = Path(path)
    if path.suffix == ".npz":
        if not images:
            raise ValueError("An .npz camera file needs the context images (--images)")
        with np.load(path, allow_pickle=False) as data:
            if "c2w" in data and "K" in data:
                c2w, K = data["c2w"], data["K"]
            else:   # FrameCrafter's keys
                c2w, K = np.linalg.inv(data["w2c_poses"]), data["intrinsics"]
            near = data["near_depth"] if "near_depth" in data else None
        if len(c2w) != len(K) or len(c2w) <= len(images):
            raise ValueError("The camera file needs one c2w/K per context image, followed by the targets")
        contexts = []
        for i, image_path in enumerate(images):
            image = Image.open(image_path).convert("RGB")
            depth = None if near is None else float(np.atleast_1d(near)[min(i, np.size(near) - 1)])
            contexts.append(View(_pose(c2w[i], np.eye(4)), _intrinsics(K[i]), image.size, image, depth))
        size = contexts[0].size
        targets = [View(_pose(c2w[i], np.eye(4)), _intrinsics(K[i]), size) for i in range(len(images), len(c2w))]
        return Scene(contexts, targets=targets, trajectory=list(targets))
    spec = json.loads(path.read_text())
    convention = spec.get("convention", "opencv")
    if convention not in ("opencv", "opengl"):
        raise ValueError("convention must be opencv or opengl")
    flip = OPENGL_TO_OPENCV if convention == "opengl" else np.eye(4)
    contexts = []
    for item in spec["contexts"]:
        image = Image.open(path.parent / item["image"]).convert("RGB")
        depth = item.get("near_depth")
        contexts.append(View(_pose(item["c2w"], flip), _intrinsics(item["K"]), image.size, image,
                             None if depth is None else float(depth)))
    if not contexts:
        raise ValueError("A spec needs at least one context image")
    first = contexts[0]
    targets = [View(_pose(t["c2w"], flip), _intrinsics(t.get("K", first.K)), tuple(t.get("size", first.size)))
               for t in spec.get("targets", [])]
    trajectory = []
    if spec.get("trajectory"):
        keys = [_pose(p, flip) for p in spec["trajectory"]]
        frames = int(spec.get("frames", len(keys)))
        key_frames = spec.get("keyframes", list(range(frames)) if len(keys) == frames else None)
        if key_frames is None:
            raise ValueError("Give one trajectory pose per frame, or 'keyframes' saying where each pose sits")
        if len(keys) == frames and list(key_frames) == list(range(frames)):
            poses = np.stack(keys)   # one pose per frame: as given (the slerp round trip moves rotations by ~1 ulp)
        else:
            from diffsynth.nvs.video import interpolate_trajectory
            poses = interpolate_trajectory(np.stack(keys), key_frames, frames)
        K = _intrinsics(spec.get("trajectory_K", first.K))
        size = tuple(spec.get("trajectory_size", first.size))
        trajectory = [View(pose, K, size) for pose in poses]
    return Scene(contexts, targets=targets, trajectory=trajectory, caption=spec.get("caption"),
                 fps=float(spec.get("fps", 10)))


def canvas_K(K, size, width, height):
    """Pixel K of an image of ``size`` (w, h) after a cover resize and centre crop to (width, height)."""
    source_w, source_h = size
    scale = max(width / source_w, height / source_h)
    resized_w, resized_h = max(width, round(source_w * scale)), max(height, round(source_h * scale))
    K = np.array(K, dtype=np.float64)
    K[0] *= resized_w / source_w
    K[1] *= resized_h / source_h
    K[0, 2] -= (resized_w - width) // 2
    K[1, 2] -= (resized_h - height) // 2
    return K


def canvas_image(image, width, height):
    """Cover resize (Lanczos) and centre crop, as training crops its views
    (``diffsynth.data_engine.posed_video.resize_crop``)."""
    source_w, source_h = image.size
    scale = max(width / source_w, height / source_h)
    resized_w, resized_h = max(width, round(source_w * scale)), max(height, round(source_h * scale))
    left, top = (resized_w - width) // 2, (resized_h - height) // 2
    return image.resize((resized_w, resized_h), Image.Resampling.LANCZOS).crop((left, top, left + width, top + height))


def default_canvas(size, short_side=768, multiple=32):
    """(width, height) with the given short side and about the aspect ratio of ``size``, in multiples of 32."""
    w, h = size
    if w >= h:
        return max(multiple, int(round(short_side * w / h / multiple)) * multiple), short_side
    return short_side, max(multiple, int(round(short_side * h / w / multiple)) * multiple)


def clip_frames(count, chunk=39):
    """Frames of a generated clip holding ``count`` trajectory frames: ``chunk``, or 17 more at a time (17n + 5)."""
    if (chunk - 5) % 17 or chunk < 5:
        raise ValueError("The clip length must be 17n + 5 (22, 39, 56, ...)")
    frames = chunk
    while frames < count:
        frames += 17
    return frames


def trajectory_chunks(count, chunk=39):
    """[start, stop) ranges that split ``count`` frames into independent clips of at most ``chunk`` frames."""
    if count < 1 or chunk < 1:
        raise ValueError("Need a nonempty trajectory and a positive chunk")
    return [(start, min(count, start + chunk)) for start in range(0, count, chunk)]
