"""Python API: load the frozen MiniMax-H3 FL2VA base with a released adapter and generate novel views.

    from inference import NVSModel, load_scene
    scene = load_scene("scene.json")
    model = NVSModel.load("models/MiniMax-H3/FL2VA", "models/ViewNeXt/viewnext.safetensors", mode="image")
    views = model.generate_views(scene.contexts, scene.targets, caption_embedding, near_depths)

One adapter serves both modes, but each mode has its own pipeline class (as in the paper's evaluations), so a loaded
model runs one mode. The protocol defaults below are those of the paper's evaluations:

- image mode (sparse views): one target per call with every context, 50 steps, the scheduler's default flow shift,
  short side 768 at the input aspect ratio;
- video mode (trajectories): 768 x 768 clips of 39 frames (17n + 5; a shorter last chunk is padded by repeating its
  last camera), each chunk generated independently from the contexts, 50 steps, flow shift 12.
"""

import os
from pathlib import Path

import numpy as np

from .scene import canvas_K, canvas_image, clip_frames, default_canvas, trajectory_chunks

MODES = ("image", "video")
VIDEO_SHIFT = 12.0
VIDEO_SIZE = 768
VIDEO_CHUNK = 39


def base_files(h3_root):
    """DiT shards and video VAE of an H3 FL2VA download (``ROOT/transformer``, ``ROOT/video_vae/source``)."""
    root = Path(h3_root)
    shards = sorted((root / "transformer").glob("model-*.safetensors"))
    vae = root / "video_vae" / "source" / "model.safetensors"
    if not shards or not vae.is_file():
        raise FileNotFoundError(f"{root}: expected transformer/model-*.safetensors and video_vae/source/model.safetensors "
                                "(hf download MiniMaxAI/MiniMax-H3 --include 'FL2VA/transformer/*' "
                                "'FL2VA/video_vae/source/*')")
    return shards, vae


def set_attention(attention):
    """'auto' keeps DiffSynth's choice (flash-attn if installed, else PyTorch SDPA); 'sdpa' forces PyTorch attention."""
    if attention == "sdpa":
        os.environ["DIFFSYNTH_ATTENTION_IMPLEMENTATION"] = "torch"
        import sys
        backend = sys.modules.get("diffsynth.core.attention.attention")
        if backend is not None:   # already imported: the choice is read from this module attribute at call time
            backend.ATTENTION_IMPLEMENTATION = "torch"
    elif attention != "auto":
        raise ValueError("attention must be auto or sdpa")


class NVSModel:
    def __init__(self, nvs, config, mode):
        self.nvs, self.config, self.mode = nvs, config, mode

    @classmethod
    def load(cls, h3_root, adapter, mode="image", device="cuda", attention="auto"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        set_attention(attention)
        os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "True")
        import torch
        from diffsynth.core import ModelConfig
        from diffsynth.nvs.checkpoint import load_adapter
        shards, vae = base_files(h3_root)
        models = [ModelConfig(path=[str(p) for p in shards]), ModelConfig(path=str(vae))]
        if mode == "video":
            from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline
            nvs = MiniMaxH3VideoNVSPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                                            model_configs=models, processor_config=None,
                                                            camera_encoding="rays")
        else:
            from diffsynth.pipelines.minimax_h3_nvs import MiniMaxH3NVSPipeline
            nvs = MiniMaxH3NVSPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device,
                                                       model_configs=models, processor_config=None,
                                                       conditioning_mode="nvs", context_mode="noisy")
        # The adapter's metadata sets everything else (camera branch, registers, view times, context mode, units).
        config = load_adapter(nvs, adapter)
        nvs.requires_grad_(False)
        nvs.eval()
        return cls(nvs, config, mode)

    @property
    def depth_normalized(self):
        from diffsynth.nvs.cameras import DEPTH_NORMALIZATIONS
        return self.nvs.camera_normalization in DEPTH_NORMALIZATIONS

    def near_depth(self, depths):
        """The unit the adapter reads: the contexts' near depths reduced by its rule (geometric mean or first)."""
        if not self.depth_normalized or depths is None:
            return None
        from diffsynth.nvs.cameras import reduce_near_depths
        return reduce_near_depths(depths, self.nvs.camera_depth_reduce)

    def generate_views(self, contexts, targets, caption_embedding, near_depths=None, *, width=None, height=None,
                       steps=50, seed=42, shift=None, targets_per_call=1):
        """Image mode: one image per target camera. ``contexts``/``targets`` are ``inference.scene.View`` objects
        (contexts with images) at their original sizes; they are mapped onto a ``width`` x ``height`` canvas
        (default: short side 768 at the first context's aspect ratio)."""
        if self.mode != "image":
            raise ValueError("This model was loaded for video mode")
        if not targets:
            raise ValueError("Image mode needs target cameras")
        if width is None or height is None:
            width, height = default_canvas(contexts[0].size)
        if len(contexts) + targets_per_call > 21:
            raise ValueError("At most 21 views per call (contexts + targets), as in training")
        images = [canvas_image(v.image, width, height) for v in contexts]
        context_c2w = [v.c2w for v in contexts]
        context_K = [canvas_K(v.K, v.size, width, height) for v in contexts]
        unit = self.near_depth(near_depths)
        out = []
        for call, start in enumerate(range(0, len(targets), targets_per_call)):
            group = targets[start:start + targets_per_call]
            c2w = np.stack(context_c2w + [t.c2w for t in group]).astype(np.float32)
            K = np.stack(context_K + [canvas_K(t.K, t.size, width, height) for t in group]).astype(np.float32)
            frames = self.nvs.generate(images, c2w, K, height=height, width=width, text_embedding=caption_embedding,
                                       reference_view=-1, num_inference_steps=steps, seed=seed + call,
                                       sampling_shift=shift, near_depth=unit)
            out.extend(frames[len(images):])
        return out

    def generate_video(self, contexts, trajectory, caption_embedding, near_depths=None, *, size=VIDEO_SIZE,
                       width=None, height=None, steps=50, seed=42, shift=VIDEO_SHIFT, chunk=VIDEO_CHUNK):
        """Video mode: one frame per trajectory camera, in chunks of at most ``chunk`` frames.

        Frames are ``width`` x ``height`` when both are given, else ``size`` x ``size`` (768 x 768, as trained and
        evaluated). A wide canvas (tested: 1376 x 768 and 1152 x 768) keeps the inputs' full width; it takes about
        1.9x the time of the square at 1376 x 768.
        """
        if (width is None) != (height is None):
            raise ValueError("Give both width and height, or neither (the size x size square)")
        width, height = (width, height) if width and height else (size, size)
        if width % 32 or height % 32:
            raise ValueError("Video frames must be multiples of 32 on each side")
        if self.mode != "video":
            raise ValueError("This model was loaded for image mode")
        if not trajectory:
            raise ValueError("Video mode needs a trajectory")
        if self.depth_normalized and near_depths is None:
            raise ValueError("This adapter needs the contexts' near depths (see inference.near_depth)")
        images = [canvas_image(v.image, width, height) for v in contexts]
        context_c2w = [v.c2w for v in contexts]
        context_K = [canvas_K(v.K, v.size, width, height) for v in contexts]
        unit = self.near_depth(near_depths)
        out = []
        for start, stop in trajectory_chunks(len(trajectory), chunk):
            targets = trajectory[start:stop]
            frames = clip_frames(len(targets), chunk)
            cameras = list(targets) + [targets[-1]] * (frames - len(targets))
            c2w = np.stack(context_c2w + [t.c2w for t in cameras]).astype(np.float32)
            K = np.stack(context_K + [canvas_K(t.K, t.size, width, height) for t in cameras]).astype(np.float32)
            clip = self.nvs.generate(images, c2w, K, num_frames=frames, height=height, width=width,
                                     text_embedding=caption_embedding, reference_view=0, num_inference_steps=steps,
                                     seed=seed, shift=shift, near_depth=unit)
            out.extend(clip[:len(targets)])
        return out
