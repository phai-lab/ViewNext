"""CPU checks of the inference package's geometry and spec handling (no weights, no GPU)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from inference import near_depth
from inference.scene import (OPENGL_TO_OPENCV, canvas_K, canvas_image, clip_frames, default_canvas, load_scene,
                             trajectory_chunks)


def look_at(eye, target=(0., 0., 0.), up=(0., -1., 0.)):
    """OpenCV c2w at ``eye`` looking at ``target`` (z forward, y down)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(-np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], axis=1)
    c2w[:3, 3] = eye
    return c2w


def project(K, c2w, point):
    q = np.linalg.inv(c2w) @ np.append(point, 1.)
    uv = K @ q[:3]
    return uv[:2] / uv[2]


def test_canvas_keeps_projections_consistent():
    K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
    c2w = look_at([0, 0, -4])
    point = np.array([0.3, -0.2, 0.5])
    for width, height in ((768, 768), (1152, 768), (512, 896)):
        K2 = canvas_K(K, (640, 480), width, height)
        u, v = project(K, c2w, point)
        scale = max(width / 640, height / 480)
        rw, rh = max(width, round(640 * scale)), max(height, round(480 * scale))
        expected = (u * rw / 640 - (rw - width) // 2, v * rh / 480 - (rh - height) // 2)
        assert np.allclose(project(K2, c2w, point), expected, atol=1e-9)
    image = canvas_image(Image.new("RGB", (640, 480)), 1152, 768)
    assert image.size == (1152, 768)


def test_default_canvas_and_clip_lengths():
    assert default_canvas((1920, 1080)) == (1376, 768)
    assert default_canvas((1080, 1920)) == (768, 1376)
    assert default_canvas((1000, 1000)) == (768, 768)
    assert clip_frames(39) == 39 and clip_frames(1) == 39 and clip_frames(40) == 56
    assert clip_frames(10, chunk=22) == 22
    with pytest.raises(ValueError):
        clip_frames(10, chunk=40)
    assert trajectory_chunks(80, 39) == [(0, 39), (39, 78), (78, 80)]


def test_near_depth_rules():
    radius = 3.0
    orbit = [look_at([radius * np.sin(a), 0., -radius * np.cos(a)]) for a in np.linspace(-0.6, 0.6, 7)]
    assert np.allclose(near_depth.meeting_point(np.stack(orbit)), 0., atol=1e-9)
    K = np.array([[400., 0, 256], [0, 400., 256], [0, 0, 1]])
    contexts = [SimpleNamespace(c2w=c, K=K, size=(512, 512), image=None, near_depth=None) for c in orbit[:2]]
    depths, rules = near_depth.estimate(contexts, [SimpleNamespace(c2w=c) for c in orbit[2:]], use_sift=False)
    assert rules == ["axes", "axes"] and np.allclose(depths, radius)
    # points on the plane z = 2 in front of the first camera: median depth 2
    rng = np.random.default_rng(0)
    local = np.c_[rng.uniform(-1, 1, (500, 2)), np.full(500, 2.)]
    world = local @ orbit[0][:3, :3].T + orbit[0][:3, 3]
    depth, count = near_depth.median_depth(world, orbit[0], K, (512, 512))
    assert count == 500 and np.isclose(depth, 2.)
    contexts[0].near_depth = 1.5
    depths, rules = near_depth.estimate(contexts, [], points=world, use_sift=False)
    assert rules[0] == "explicit" and depths[0] == 1.5 and rules[1] in ("points", "axes")


def test_spec_json_npz_and_conventions(tmp_path):
    Image.new("RGB", (320, 240), (90, 120, 30)).save(tmp_path / "a.png")
    K = [[300., 0, 160], [0, 300., 120], [0, 0, 1]]
    c0, c1 = look_at([0, 0, -3]), look_at([1, 0, -3])
    spec = dict(convention="opengl", contexts=[dict(image="a.png", c2w=(c0 @ OPENGL_TO_OPENCV).tolist(), K=K,
                                                    near_depth=2.5)],
                targets=[dict(c2w=(c1 @ OPENGL_TO_OPENCV)[:3].tolist())],
                trajectory=[(c0 @ OPENGL_TO_OPENCV).tolist(), (c1 @ OPENGL_TO_OPENCV).tolist()],
                keyframes=[0, 38], frames=39, caption="a green wall")
    (tmp_path / "scene.json").write_text(json.dumps(spec))
    scene = load_scene(tmp_path / "scene.json")
    assert np.allclose(scene.contexts[0].c2w, c0) and np.allclose(scene.targets[0].c2w, c1)
    assert scene.contexts[0].near_depth == 2.5 and scene.caption == "a green wall"
    assert len(scene.trajectory) == 39 and np.allclose(scene.trajectory[-1].c2w, c1)
    assert scene.targets[0].size == (320, 240) and np.allclose(scene.targets[0].K, K)
    np.savez(tmp_path / "cams.npz", c2w=np.stack([c0, c1]), K=np.stack([K, K]))
    scene = load_scene(tmp_path / "cams.npz", [tmp_path / "a.png"])
    assert len(scene.contexts) == 1 and len(scene.targets) == 1 and scene.contexts[0].size == (320, 240)


def test_near_depth_unit_follows_the_adapter():
    from inference.model import NVSModel
    model = NVSModel(SimpleNamespace(camera_normalization="depth", camera_depth_reduce="geomean"), {}, "video")
    assert model.depth_normalized and np.isclose(model.near_depth([1., 4.]), 2.)
    model = NVSModel(SimpleNamespace(camera_normalization="mean-radius", camera_depth_reduce="first"), {}, "image")
    assert model.near_depth([1., 4.]) is None


def test_cli_arguments():
    from inference.cli import main, parser
    args = parser().parse_args(["generate", "--mode", "video", "--spec", "s.json", "--h3", "h", "--adapter", "a",
                                "--output", "o", "--steps", "6"])
    assert args.steps == 6 and args.chunk == 39 and args.shift is None
    with pytest.raises(SystemExit):
        main(["generate", "--mode", "video", "--spec", "s.json", "--h3", "h", "--adapter", "a", "--output", "o",
              "--chunk", "40"])


def test_pipeline_signatures_match_the_calls():
    """The keywords inference/model.py passes exist on the pipelines it drives."""
    import inspect
    from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline
    from diffsynth.pipelines.minimax_h3_nvs import MiniMaxH3NVSPipeline
    image = inspect.signature(MiniMaxH3NVSPipeline.generate).parameters
    video = inspect.signature(MiniMaxH3VideoNVSPipeline.generate).parameters
    assert {"height", "width", "text_embedding", "reference_view", "num_inference_steps", "seed", "sampling_shift",
            "near_depth"} <= set(image)
    assert {"num_frames", "height", "width", "text_embedding", "reference_view", "num_inference_steps", "seed",
            "shift", "near_depth"} <= set(video)
    loader = inspect.signature(MiniMaxH3NVSPipeline.from_pretrained).parameters
    assert {"conditioning_mode", "context_mode"} <= set(loader)


class FakePipeline:
    """Records the calls inference/model.py makes and returns blank frames of the requested count."""
    camera_normalization, camera_depth_reduce = "depth", "geomean"

    def __init__(self):
        self.calls = []

    def generate(self, images, c2w, intrinsics, *, height, width, num_frames=None, **kwargs):
        self.calls.append(dict(images=images, c2w=c2w, K=intrinsics, height=height, width=width,
                               num_frames=num_frames, **kwargs))
        count = num_frames if num_frames is not None else len(c2w) - len(images)
        prefix = [] if num_frames is not None else list(images)
        return prefix + [Image.new("RGB", (width, height)) for _ in range(count)]


def test_generation_calls_follow_the_protocol():
    from inference.model import NVSModel
    from inference.scene import View
    K = np.array([[500., 0, 320], [0, 500., 180], [0, 0, 1]])
    poses = [look_at([np.sin(a), 0., -3.]) for a in np.linspace(-0.5, 0.5, 45)]
    contexts = [View(poses[i], K, (640, 360), Image.new("RGB", (640, 360))) for i in (0, 22)]
    targets = [View(p, K, (640, 360)) for p in poses]
    video = NVSModel(FakePipeline(), {}, "video")
    frames = video.generate_video(contexts, targets, "caption", [1., 4.])
    assert len(frames) == 45 and all(f.size == (768, 768) for f in frames)
    first, second = video.nvs.calls
    assert first["num_frames"] == 39 and second["num_frames"] == 39 and len(second["c2w"]) == 2 + 39
    assert np.allclose(second["c2w"][2 + 5], poses[44]) and np.allclose(second["c2w"][-1], poses[44])   # padded
    assert first["shift"] == 12.0 and first["reference_view"] == 0 and np.isclose(first["near_depth"], 2.)
    image = NVSModel(FakePipeline(), {}, "image")
    frames = image.generate_views(contexts, targets[:3], "caption", [1., 4.])
    assert len(frames) == 3 and frames[0].size == (1376, 768) and len(image.nvs.calls) == 3
    call = image.nvs.calls[0]
    assert call["sampling_shift"] is None and call["reference_view"] == -1 and len(call["c2w"]) == 3
    assert np.allclose(call["K"][0], canvas_K(K, (640, 360), 1376, 768))
    with pytest.raises(ValueError):
        image.generate_video(contexts, targets, "caption", [1., 4.])
