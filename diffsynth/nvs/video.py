"""Camera-controlled video from posed context frames on the MiniMax-H3 backbone.

M context frames, each with its camera, condition one target clip of T frames that follows a given camera
trajectory. The clip uses H3's native video latents: T = 17n + 5 frames encode to L = 5n + 2 latents, each
17-frame clip giving latents over [1, 4, 4, 4, 4] frames with the last three latents dropped.

Layout (native FL2VA): ``[text | M context anchors | L target latents | pad]``. Every context is an
independent image latent at the first frame's time on the target spatial grid, as FL2VA places its
first-frame keyframe; target latents take the native video time grid. Every latent carries one camera: a
context its own, a target latent the first frame of its frame group (SolarWM's convention). Cameras enter as
additive Plucker rays or camera PRoPE exactly as in image NVS, and the flow loss covers targets only.

Keyframe context times (``context_time="keyframe"``, 10-23, one model for image and video NVS): context ``i`` sits on
the single-frame slot ``5i`` of H3's video time grid (frame ``17i``), exactly where image NVS's keyframe packing
(``view_time="keyframe"``) puts its view ``i``, and the target latents follow on the native grid from slot ``5M``
(frame ``17M``): a one-frame latent, then four-frame ones. Image and video samples then share the contexts' positions.

Camera branch frame slots (10-23, "prope-branch" with ``frame_slots`` S): slot ``s`` of a target latent takes the ray
frames of its group's frame ``s`` (``latent_slot_frames``), so the branch sees every frame's camera; contexts and
one-frame latents repeat their camera in every slot, and the other frames join the representative cameras'
normalized frame without changing it (``diffsynth.nvs.cameras.normalize_cameras_like``). Depth camera units
(``camera_normalization="depth"``, 10-07) read the sample's near depth as image NVS does. A branch with time channels
(``time_dims``, 10-24) also takes the time of each slot's frame on H3's grid from the packing (``build_video_packed``'s
``img_frame_times``).

Joint training keeps image NVS alive in the same adapter: samples marked ``task="nvs"`` (an ``NVSDataset`` scene) go
through image NVS's own path, every view an independent image latent in the image packing (``view_time``).

Camera tokens (``diffsynth.nvs.camera_tokens``) give every context and target latent one token that holds all
of its frames (``latent_view_groups``): a context or one-frame latent fills slot 0, a four-frame latent all four
slots in time order. Each token sits right before its latent's rows. Frame tokens ("frame-token", 10-24) give every
frame its own token instead (four before a four-frame latent), its absolute camera at the frame's exact native time
(``build_video_packed(frame_tokens=True)``), with no rays, PRoPE or camera branch.

With ``group_rays`` a target latent also sees the cameras of the other frames of its group (up to three):
coarse rays, 2x2 per 16-pixel latent cell, in the same normalization as the main rays, through a separate
zero-initialized projection (``video_ray_proj``), so an image NVS adapter can initialize the rest unchanged.

Camera dropout and camera guidance (10-24). Video mode of the unified adapter flickers less than image mode but follows
the cameras worse (Atlas bench and DL3DV-O: VGGT-Omega relative rotation error ~3.8 deg against ~2.1). CameraCtrl II
(ICCV 2025) trains with ~20% null-camera samples and samples with camera classifier-free guidance (w 8, shift 12); its
ablation of this gives TransErr 0.2098 -> 0.1830 and RotErr 1.97 -> 1.74. run.py ``--video-camera-dropout P`` drops the
"prope-branch" cameras of a fraction P of the video steps on every rank (``video_camera_dropped``: the camera branch's
gate, ``diffsynth.nvs.camera_branch``); adapters record it (``VIDEO_CAMERA_DROPOUT``). ``generate(camera_guidance=w)``
adds a pass without the camera branches and steps with ``free + w * (cond - free)``.
"""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..diffusion import FlowMatchScheduler
from ..models.minimax_h3_dit import patchify_video
from .camera_tokens import draw_view_ids, insert_camera_rows
from .cameras import (DEPTH_FACTOR, DEPTH_NORMALIZATIONS, _cameras, camera_token_features, frame_token_features,
                      normalize_cameras)
from ..pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder
from ..pipelines.minimax_h3_nvs import (
    NVS_DOWNSAMPLE, NVS_LATENT_CHANNELS, NVS_TOKEN_ENCODINGS, MiniMaxH3NVSPipeline, camera_geometry,
    frame_normalization, image_register_matrices, make_nvs_condition, model_fn_minimax_h3_nvs,
)
from .prope import PropeConfig


VIDEO_CLIP_FRAMES = 17
VIDEO_LATENTS_PER_CLIP = 5
VIDEO_FORMAT = "posed-context-video-fl2va-v1"
# Contexts at the first frame's time (FL2VA's keyframe anchor, the original) or on the single-frame slots 5i (10-23).
VIDEO_CONTEXT_TIMES = ("first", "keyframe")
IMAGE_NVS_TASK = "nvs"        # ``sample["task"]`` of the image NVS scenes of joint image + video training
GROUP_RAY_OFFSETS = (4, 12)   # pixel rows/columns sampled inside each 16-pixel latent cell
GROUP_RAY_FRAMES = 3          # frames of a latent's group besides its representative first frame
GROUP_RAY_CELL_CHANNELS = 6 * len(GROUP_RAY_OFFSETS) ** 2 * GROUP_RAY_FRAMES   # 72 per latent cell
GROUP_RAY_DIM = GROUP_RAY_CELL_CHANNELS * 4                                  # 288 per 2x2-cell H3 token
# Video camera dropout (10-24): the adapter metadata key, and the draw a run's signature records.
VIDEO_CAMERA_DROPOUT = "video_camera_dropout"
VIDEO_CAMERA_DROPOUT_DRAW = "sha256('video-camera-dropout:{seed}:{step}:{rank}')[:8] / 2**64 < probability"


def video_camera_dropped(seed, step, rank, probability):
    """Whether ``rank`` trains its video step ``step`` (0-based) without cameras (run.py --video-camera-dropout).

    A hash of (seed, step, rank), like the caption dropout's draw: a resume replays it, every rank draws its own, and it
    takes no number from torch's, numpy's or Python's generators, so the noise, timesteps and data of a run with
    dropout stay those of the same run without it.
    """
    if not 0 <= probability < 1:
        raise ValueError("Video camera dropout takes a probability in [0, 1)")
    if not probability:
        return False
    digest = hashlib.sha256(f"video-camera-dropout:{int(seed)}:{int(step)}:{int(rank)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < probability


def video_camera_gate(seed, step, rank, probability, *, image_step=False):
    """``training_loss``'s ``camera_branch_gate`` for one rank's step: None without dropout and on the image steps of
    joint training (image NVS never drops), else 0. when ``video_camera_dropped`` and 1. otherwise."""
    if not probability or image_step:
        return None
    return 0. if video_camera_dropped(seed, step, rank, probability) else 1.


def video_camera_dropout_record(previous, start_step, probability):
    """The adapter metadata ``VIDEO_CAMERA_DROPOUT``: ``[{"from_step", "probability"}, ...]`` in the run's step numbering.

    ``previous`` is the record of the checkpoint a run resumes (None for a run from step 0). A segment starts at
    ``start_step`` when the probability differs from the last segment's (0 before the first), so a run branched from a
    run without dropout (uv-kf32-cd20: step 6000) records where dropout began, and adapters trained without it get an
    empty record (no metadata key, unchanged).
    """
    segments = [dict(segment) for segment in previous or ()]
    if float(probability) != (segments[-1]["probability"] if segments else 0.):
        segments.append(dict(from_step=int(start_step), probability=float(probability)))
    return segments


def trained_with_camera_dropout(config):
    """Whether an adapter's video steps trained without cameras at some point (its ``VIDEO_CAMERA_DROPOUT`` record)."""
    return any(segment.get("probability", 0) > 0 for segment in config.get(VIDEO_CAMERA_DROPOUT) or ())


def video_latent_count(num_frames):
    """Latents of a ``17n + 5`` frame clip; other lengths are rejected rather than padded."""
    num_frames = int(num_frames)
    clips, rest = divmod(num_frames - 5, VIDEO_CLIP_FRAMES)
    if num_frames < 5 or rest:
        raise ValueError("H3 video clips need 17n + 5 frames (5, 22, 39, 56, 73, ...)")
    return VIDEO_LATENTS_PER_CLIP * clips + 2


def latent_frame_groups(num_frames):
    """The (first, last) clip frame covered by every target latent, in latent order."""
    groups = []
    for index in range(video_latent_count(num_frames)):
        clip, slot = divmod(index, VIDEO_LATENTS_PER_CLIP)
        start = VIDEO_CLIP_FRAMES * clip
        groups.append((start, start) if slot == 0 else (start + 4 * slot - 3, start + 4 * slot))
    return groups


def latent_camera_frames(num_frames, which="first"):
    """The clip frame whose camera represents each target latent: the first frame of its group (``which`` "last",
    10-26: its last frame, the one a 4-frame latent's content is closest to)."""
    if which not in ("first", "last"):
        raise ValueError("A latent's camera is its group's first or last frame")
    return [first if which == "first" else last for first, last in latent_frame_groups(num_frames)]


def latent_slot_frames(num_frames, slots):
    """The clip frame of each frame slot of every target latent (a camera branch's ``frame_slots``).

    Slot ``s`` of a group of ``n`` frames reads its frame ``s * n // slots``: four slots take a four-frame group's
    frames in order, slot 0 is the representative first frame, and a one-frame latent repeats its frame.
    """
    if type(slots) is not int or slots < 1:
        raise ValueError("Frame slots must be a positive integer")
    return [[first + slot * (last - first + 1) // slots for slot in range(slots)]
            for first, last in latent_frame_groups(num_frames)]


def latent_slot_cameras(c2w, intrinsics, num_context, num_frames, slots):
    """``[M + L, slots, 4, 4]`` cameras and ``[M + L, slots, 3, 3]`` intrinsics of every latent's frame slots.

    A context has its own camera in every slot; a target latent its ``latent_slot_frames``.
    """
    c2w, intrinsics = torch.as_tensor(c2w), torch.as_tensor(intrinsics)
    if len(c2w) != num_context + num_frames or len(intrinsics) != len(c2w):
        raise ValueError("Cameras must describe M context frames followed by every target frame")
    index = torch.tensor([[view] * slots for view in range(num_context)]
                         + [[num_context + frame for frame in frames]
                            for frames in latent_slot_frames(num_frames, slots)])
    return c2w[index], intrinsics[index]


def frame_slot_cameras(c2w, intrinsics, num_context, num_frames, slots):
    """``camera_geometry`` keywords with every latent's slot cameras, or none for one slot."""
    if slots == 1:
        return {}
    slot_c2w, slot_intrinsics = latent_slot_cameras(c2w, intrinsics, num_context, num_frames, slots)
    return dict(slot_c2w=slot_c2w, slot_intrinsics=slot_intrinsics)


def four_frame_views(num_context, num_frames):
    """View indices (contexts first) of the 4-frame target latents (``build_video_packed``'s ``four_frame_latents``)."""
    return [num_context + t for t, (first, last) in enumerate(latent_frame_groups(num_frames)) if last > first]


def register_single_views(num_context, num_frames):
    """View indices (contexts first) of every single-frame latent: the contexts and the single-frame targets (10-27,
    registers on every frame)."""
    four = set(four_frame_views(num_context, num_frames))
    return [view for view in range(num_context + video_latent_count(num_frames)) if view not in four]


def frame_query_matrices(c2w, intrinsics, num_context, num_frames, height, width, reference_view, prope, *, pool,
                         normalization, near_depth, depth_factor, grid=0, latent_camera_frame="first",
                         singles=False):
    """``[4 * L4, cells, 2, 4, 4]``: UCPE ray transforms of the coarse per-frame query rows (10-25,
    ``diffsynth.nvs.frame_query_tokens``) of every 4-frame target latent, latent-major, frame k inner, on cells of
    ``pool`` x the DiT token, normalized exactly as the camera branch's slot transforms. ``grid`` G (10-26 registers):
    on a fixed G x G grid of cells over the image instead (``ray_view_matrices`` ``grid``)."""
    from .prope import ray_view_matrices
    latent_c2w, latent_k = latent_cameras(c2w, intrinsics, num_context, num_frames, latent_camera_frame)
    slot_c2w, slot_k = latent_slot_cameras(c2w, intrinsics, num_context, num_frames, 4)
    matrices = ray_view_matrices(latent_c2w, latent_k, height, width, token_size=2 * NVS_DOWNSAMPLE * pool,
                                 grid=(grid, grid) if grid else None,
                                 reference_view=reference_view, config=prope, slot_c2w=slot_c2w,
                                 slot_intrinsics=slot_k, normalization=normalization, num_context=num_context,
                                 near_depth=near_depth, depth_factor=depth_factor)   # [V, cells, 4, 2, 4, 4]
    four = four_frame_views(num_context, num_frames)
    out = matrices[four].permute(0, 2, 1, 3, 4, 5).flatten(0, 1)
    if singles:   # 10-27: then one register set per single-frame latent (``register_single_views``), its own camera
        out = torch.cat((out, matrices[register_single_views(num_context, num_frames)][:, :, 0]))
    return out.contiguous()


def frame_query_cameras(c2w, intrinsics, num_context, num_frames, height, width, reference_view, *, normalization,
                        near_depth, depth_factor):
    """``[4 * L4, FRAME_TOKEN_DIM]``: the camera token inputs of the per-frame query rows (10-25, the user's per-frame
    camera tokens), latent-major, frame k inner as ``frame_query_matrices``: each frame's coarse Plucker rays in the
    run's normalized scene frame (``frame_token_features``, the 10-24 frame tokens' input), every frame its own camera,
    frame 0 included."""
    c2w, intrinsics = torch.as_tensor(c2w), torch.as_tensor(intrinsics)
    latent_c2w, _ = latent_cameras(c2w, intrinsics, num_context, num_frames)
    frames = []
    for first, last in latent_frame_groups(num_frames):
        if last > first:
            if last - first != 3:
                raise ValueError("Frame query cameras take four-frame latents")
            frames += [num_context + frame for frame in range(first, last + 1)]
    return frame_token_features(latent_c2w, c2w[frames], intrinsics[frames], height, width,
                                reference_view=reference_view,
                                **frame_normalization(normalization, num_context, near_depth, depth_factor))


def latent_view_groups(num_context, num_frames):
    """Frame indices (contexts first, then clip frames) of every context and target latent, in time order."""
    return [[index] for index in range(num_context)] + [
        list(range(num_context + first, num_context + last + 1)) for first, last in latent_frame_groups(num_frames)]


def latent_cameras(c2w, intrinsics, num_context, num_frames, which="first"):
    """Context cameras followed by one representative camera per target latent (``latent_camera_frames``)."""
    c2w, intrinsics = torch.as_tensor(c2w), torch.as_tensor(intrinsics)
    if len(c2w) != num_context + num_frames or len(intrinsics) != len(c2w):
        raise ValueError("Cameras must describe M context frames followed by every target frame")
    index = torch.tensor([*range(num_context), *(num_context + f for f in latent_camera_frames(num_frames, which))])
    return c2w[index], intrinsics[index]


def group_ray_features(c2w, intrinsics, num_context, num_frames, height, width, reference_view=0):
    """``[M + L, 72, H/16, W/16]`` rays of the other frames of every target latent's frame group.

    The frames are normalized exactly as the latent cameras (``normalize_cameras`` over the M + L latent
    cameras, same reference and scale), so these rays extend the main ones. Per latent cell the channels are
    ``[frame slot (3), ray channel (6), row (2), column (2)]``; contexts, one-frame groups and absent frames
    are zero.
    """
    c2w = _cameras(c2w)
    intrinsics = torch.as_tensor(intrinsics, dtype=torch.float32)
    if len(c2w) != num_context + num_frames or intrinsics.shape != (len(c2w), 3, 3):
        raise ValueError("Cameras must describe M context frames followed by every target frame")
    if height % 16 or width % 16:
        raise ValueError("Image dimensions must be multiples of 16")
    latent_c2w, _ = latent_cameras(c2w, intrinsics, num_context, num_frames)
    _, scale = normalize_cameras(latent_c2w, reference_view)
    reference = latent_c2w[reference_view]
    rotation = reference[:3, :3].T
    h, w = height // 16, width // 16
    offsets = torch.tensor(GROUP_RAY_OFFSETS, dtype=torch.float32) + .5
    ys = (torch.arange(h, dtype=torch.float32)[:, None] * 16 + offsets).reshape(-1)
    xs = (torch.arange(w, dtype=torch.float32)[:, None] * 16 + offsets).reshape(-1)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pixels = torch.stack((grid_x, grid_y, torch.ones_like(grid_x)), dim=-1)
    groups = latent_frame_groups(num_frames)
    features = torch.zeros(num_context + len(groups), GROUP_RAY_CELL_CHANNELS, h, w)
    per_frame = GROUP_RAY_CELL_CHANNELS // GROUP_RAY_FRAMES
    for index, (first, last) in enumerate(groups):
        for slot, frame in enumerate(range(first + 1, last + 1)):
            pose, k = c2w[num_context + frame], intrinsics[num_context + frame]
            directions = F.normalize(torch.einsum("ij,hwj->hwi", rotation @ pose[:3, :3] @ torch.linalg.inv(k),
                                                  pixels), dim=-1)
            origin = ((pose[:3, 3] - reference[:3, 3]) @ rotation.T) / scale
            rays = torch.cat((directions, torch.cross(origin.expand_as(directions), directions, dim=-1)), dim=-1)
            features[num_context + index, slot * per_frame:(slot + 1) * per_frame] = F.pixel_unshuffle(
                rays.permute(2, 0, 1)[None], len(GROUP_RAY_OFFSETS))[0]
    return features


def group_ray_condition(features):
    """Pack ``[V, 72, h, w]`` group rays into one ``[tokens, 288]`` row per 2x2 H3 patch, like the condition."""
    return patchify_video(features.permute(1, 0, 2, 3).unsqueeze(0))


def _quaternion(rotation):
    """Unit quaternion (w, x, y, z) of a rotation matrix (Shepperd's method)."""
    m = rotation
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def _rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, t):
    dot = float(q0 @ q1)
    if dot < 0:  # the shorter way round
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


def interpolate_trajectory(key_c2w, key_frames, num_frames):
    """A ``[num_frames, 4, 4]`` camera path through ``key_c2w`` placed at clip frames ``key_frames``.

    Rotations are slerped and positions interpolated linearly between neighbouring keys; frames before the
    first key or after the last hold that key's pose.
    """
    poses = np.asarray(key_c2w, dtype=np.float64)
    keys = np.asarray(key_frames, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or len(poses) != len(keys) or not len(keys):
        raise ValueError("Need one 4x4 camera-to-world pose per key frame")
    if np.any(np.diff(keys) <= 0):
        raise ValueError("Key frames must be strictly increasing")
    quaternions = [_quaternion(pose[:3, :3]) for pose in poses]
    out = np.tile(np.eye(4), (num_frames, 1, 1))
    for frame in range(num_frames):
        if len(keys) == 1 or frame <= keys[0]:
            i, t = 0, 0.
        elif frame >= keys[-1]:
            i, t = len(keys) - 2, 1.
        else:
            i = int(np.searchsorted(keys, frame, side="right")) - 1
            t = (frame - keys[i]) / (keys[i + 1] - keys[i])
        j = min(i + 1, len(keys) - 1)
        out[frame, :3, :3] = _rotation(_slerp(quaternions[i], quaternions[j], t))
        out[frame, :3, 3] = (1 - t) * poses[i, :3, 3] + t * poses[j, :3, 3]
    return out


def build_video_packed(num_context, latent_t, latent_h, latent_w, text_len, device, camera_tokens=False,
                       context_time="first", frame_tokens=False):
    """Native FL2VA packing with every context as a first-frame keyframe anchor; no audio rows.

    ``context_time="keyframe"`` (10-23) moves context ``i`` to the grid's single-frame slot ``5i`` (frame ``17i``,
    where image NVS's keyframe packing puts view ``i``) and the target latents to the native grid from slot ``5M``
    on (frame ``17M``); rows, spatial positions and tags are unchanged. With ``camera_tokens`` every context and
    target latent is preceded by its camera row; with ``frame_tokens`` too (10-24) by one camera row per frame: one for
    a context or one-frame latent, four for a four-frame latent, at the frames' native times
    (``insert_camera_rows``).

    ``img_frame_times`` (10-24, for the camera branch's time channels, ``diffsynth.nvs.camera_branch``): ``[visual rows,
    4]``, the H3 time of every frame of each row's latent, rows in ``img_pos`` order. H3's grid gives a latent the time
    of its first frame and advances 5/3 per frame (``_video_t_grid``), so frame j of a four-frame latent sits at its
    time + 5j/3; a context or one-frame latent repeats its time. Image packings have none.
    """
    if num_context < 1 or latent_t < 1 or type(text_len) is not int or text_len < 1:
        raise ValueError("Need context frames, target latents and text tokens")
    if min(latent_h, latent_w) < 1 or latent_h % 2 or latent_w % 2:
        raise ValueError("Need an even latent spatial grid")
    if context_time not in VIDEO_CONTEXT_TIMES:
        raise ValueError(f"context_time must be one of {VIDEO_CONTEXT_TIMES}")
    builder = MiniMaxH3Unit_PackedSequenceBuilder()
    packed = builder._build_packed_fl2va(text_len, latent_t, latent_h, latent_w, 0, [0] * num_context)
    rows = (latent_h // 2) * (latent_w // 2)
    if context_time == "keyframe":
        stride = VIDEO_LATENTS_PER_CLIP
        grid = builder._video_t_grid(stride * num_context + latent_t, float(text_len))
        times = torch.cat((grid[:stride * num_context:stride], grid[stride * num_context:]))
        packed["img_position_ids"][0, packed["img_pos"], 0] = times.repeat_interleave(rows)
    # Target latent k has grid slot k (FL2VA) or 5M + k (keyframe): either way H3's k mod 5 frame count.
    frames = torch.tensor([1] * num_context + [builder._FRAME_PER_TOKEN[k % builder._T_GROUP] for k in range(latent_t)],
                          dtype=torch.float64)
    width = max(builder._FRAME_PER_TOKEN)
    steps = torch.minimum(torch.arange(width, dtype=torch.float64), frames[:, None] - 1) * builder._FRAME_RESCALE
    start = packed["img_position_ids"][0, packed["img_pos"], 0].view(num_context + latent_t, rows)
    frame_times = (start[:, :, None] + steps[:, None]).reshape(-1, width)
    packed["max_seqlen"] = int(packed["cu_seqlens"][1])
    if frame_tokens and not camera_tokens:
        raise ValueError("Frame tokens are camera tokens: pass camera_tokens=True")
    if camera_tokens:
        frames = None
        if frame_tokens:
            frames = [1] * num_context + [1 if index % VIDEO_LATENTS_PER_CLIP == 0 else 4 for index in range(latent_t)]
        packed = insert_camera_rows(packed, (latent_h // 2) * (latent_w // 2), frames)
    else:
        # 10-25: the views (contexts first) that are 4-frame target latents, for the phase readout
        # (diffsynth.nvs.phase_readout; image NVS packings have no such key).
        packed["four_frame_latents"] = tuple(num_context + index for index in range(latent_t)
                                             if index % VIDEO_LATENTS_PER_CLIP)
    packed["img_frame_times"] = frame_times   # visual rows keep their order with camera rows
    return builder._to_device(packed, device)


def pack_video_scenes(packeds, view_counts):
    """10-28 several clips in one DiT forward: their ``build_video_packed`` layouts (each with its own context count,
    latent count and text length) as independent attention segments of one sequence, ``[text_0 | rows_0 | text_1 |
    rows_1 | ... | pad]``, as image NVS packs scenes (``build_nvs_packed_group``); ``view_counts`` are the clips' latent
    counts (contexts plus target latents). Every clip keeps its positions, tags and frame times; ``scene_index`` maps
    tokens to clips. ``four_frame_latents`` and ``register_singles`` index the packed views (clips in order), the
    clips' ``frame_query_matrices`` are concatenated in clip order, and ``scene_packings``/``scene_views`` keep the
    clips' own layouts, from which ``frame_query_tokens.extend_packed_group`` puts each clip's registers inside its
    own segment."""
    view_counts = [int(count) for count in view_counts]
    if len(packeds) < 2 or len(view_counts) != len(packeds) or min(view_counts) < 1:
        raise ValueError("Pack two or more clips, with each clip's latent count")
    if any("camera_pos" in packed or "frame_query_cameras" in packed or packed["cu_seqlens"].numel() not in (2, 3)
           or "img_frame_times" not in packed for packed in packeds):
        raise ValueError("Packing takes single-clip video layouts without camera rows or frame query camera tokens")
    if len({"frame_query_matrices" in packed for packed in packeds}) > 1 or len(
            {bool(packed.get("register_singles")) for packed in packeds}) > 1:
        raise ValueError("Packed clips must all have frame query rows (and single-frame registers) or none")
    builder = MiniMaxH3Unit_PackedSequenceBuilder()
    used = [int(packed["cu_seqlens"][1]) for packed in packeds]
    offsets = [0]
    for length in used:
        offsets.append(offsets[-1] + length)
    seq_len = builder._aligned_seq_len(offsets[-1])
    first = packeds[0]
    device = first["img_pos"].device
    positions = first["img_position_ids"].new_zeros(1, seq_len, first["img_position_ids"].shape[-1])
    token_tags = first["token_tags"].new_full((seq_len,), -1)
    scene_index = torch.zeros(seq_len, dtype=torch.long, device=device)
    img_pos, text_pos, frame_times, four, singles = [], [], [], [], []
    views_before = 0
    for index, (packed, offset, length, views) in enumerate(zip(packeds, offsets, used, view_counts)):
        if len(packed["img_pos"]) % views:
            raise ValueError("A clip's visual rows must split into its latent count")
        positions[0, offset:offset + length] = packed["img_position_ids"][0, :length]
        token_tags[offset:offset + length] = packed["token_tags"][:length]
        scene_index[offset:offset + length] = index
        img_pos.append(packed["img_pos"] + offset)
        text_pos.append(packed["text_pos"] + offset)
        frame_times.append(packed["img_frame_times"])
        four += [view + views_before for view in packed.get("four_frame_latents", ())]
        singles += [view + views_before for view in packed.get("register_singles", ())]
        views_before += views
    out = dict(img_pos=torch.cat(img_pos), audio_pos=first["audio_pos"].new_zeros(0), text_pos=torch.cat(text_pos),
               img_position_ids=positions, token_tags=token_tags,
               cu_seqlens=torch.tensor([*offsets, seq_len], dtype=torch.int32, device=first["cu_seqlens"].device),
               seq_len=seq_len, scene_index=scene_index, max_seqlen=max(used), four_frame_latents=tuple(four),
               img_frame_times=torch.cat(frame_times), scene_packings=list(packeds), scene_views=view_counts)
    if "frame_query_matrices" in first:
        out["frame_query_matrices"] = torch.cat([packed["frame_query_matrices"] for packed in packeds])
    if singles:
        out["register_singles"] = tuple(singles)
    return out


def pack_image_register_scenes(group, packeds, view_counts):
    """11-04 joint image scenes with registers on every view (10-27 ``--frame-query-register-all``) in one forward:
    ``group`` is their image NVS group layout (``build_nvs_packed_group``: the scenes' own single-scene layouts end to
    end), to which this adds what ``frame_query_tokens.extend_packed_group`` needs to put every scene's registers
    inside its own segment, as ``pack_video_scenes`` does for clips: ``scene_packings``/``scene_views`` (the scenes'
    own layouts), ``register_singles`` (every view, as packed view indices) and the scenes' ``frame_query_matrices``
    in scene order."""
    view_counts = [int(count) for count in view_counts]
    if len(packeds) < 2 or len(view_counts) != len(packeds):
        raise ValueError("Pack two or more scenes, with each scene's view count")
    if any("frame_query_matrices" not in packed or packed.get("four_frame_latents")
           or tuple(packed.get("register_singles", ())) != tuple(range(views))
           or len(packed["frame_query_matrices"]) != views for packed, views in zip(packeds, view_counts)):
        raise ValueError("Packed image scenes must all carry registers on every view")
    bounds = [0]
    for packed in packeds:
        bounds.append(bounds[-1] + int(packed["cu_seqlens"][1]))
    if group["cu_seqlens"].tolist()[:len(bounds)] != bounds:
        raise ValueError("The group layout must be the scenes' own layouts end to end")
    return dict(group, register_singles=tuple(range(sum(view_counts))),
                frame_query_matrices=torch.cat([packed["frame_query_matrices"] for packed in packeds]),
                scene_packings=list(packeds), scene_views=view_counts)


def video_frames_to_tensor(pipe, frames):
    """PIL frames as one ``[1, 3, T, H, W]`` float32 clip in [0, 1], as the H3 video VAE expects."""
    return torch.cat([pipe.preprocess_image(frame.convert("RGB"), torch_dtype=torch.float32,
                                            min_value=0, max_value=1).unsqueeze(2) for frame in frames], dim=2)


@torch.no_grad()
def encode_video_clip(pipe, frames, *, tiled=True, tile_size=256, tile_overlap=64):
    """One native H3 video encode of a ``17n + 5`` frame clip as ``[1, 24, L, h, w]``."""
    count = video_latent_count(len(frames))
    pipe.load_models_to_device(["video_vae"])
    latent = pipe.video_vae.encode_video(video_frames_to_tensor(pipe, frames).to(pipe.device),
                                         dtype=pipe.torch_dtype, process_image=False,
                                         tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
    if latent.ndim != 5 or latent.shape[:3] != (1, NVS_LATENT_CHANNELS, count):
        raise ValueError(f"H3 video VAE returned {tuple(latent.shape)}, expected {count} latents")
    return latent.to(device=pipe.device, dtype=pipe.torch_dtype)


@torch.no_grad()
def decode_video_clip(pipe, latents, *, tiled=True, tile_size=256, tile_overlap=64):
    """Decode ``[1, 24, L, h, w]`` target latents to PIL frames with H3's temporal decoder."""
    pipe.load_models_to_device(["video_vae"])
    pixels = pipe.video_vae.decode_video(latents, dtype=pipe.torch_dtype, process_image=False,
                                         tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
    if pixels.ndim != 5 or pixels.shape[:2] != (1, 3):
        raise ValueError("H3 video decoder must return one RGB clip")
    return [pipe.vae_output_to_image(pixels[:, :, index], min_value=0, max_value=1)
            for index in range(pixels.shape[2])]


class MiniMaxH3VideoNVSPipeline(MiniMaxH3NVSPipeline):
    """Several posed context frames plus a target camera trajectory generate one video clip.

    Training samples hold ``images`` (M contexts then T clip frames), their ``c2w``/``K`` and
    ``num_context``, as ``diffsynth.data_engine.posed_video`` produces. Only ``conditioning_mode="nvs"``
    (FL2VA packing with a cached text embedding) is supported.
    """

    task = "video"

    def __init__(self, pipe, context_mode="clean", conditioning_mode="nvs", ref2va_position_mode="zero_temporal",
                 camera_encoding="prope", prope=None, require_vae=True, group_rays=False):
        if conditioning_mode != "nvs":
            raise ValueError("Video NVS supports FL2VA packing with a cached text embedding only")
        super().__init__(pipe, context_mode=context_mode, conditioning_mode=conditioning_mode,
                         ref2va_position_mode=ref2va_position_mode, camera_encoding=camera_encoding,
                         prope=prope, require_vae=require_vae)
        self.group_rays = False
        self.video_context_time = "first"
        if group_rays:
            self.enable_group_rays()

    def set_camera_encoding(self, camera_encoding, prope=None, **options):
        """See ``MiniMaxH3NVSPipeline.set_camera_encoding``; camera tokens replace group rays."""
        if camera_encoding in NVS_TOKEN_ENCODINGS and getattr(self, "group_rays", False):
            raise ValueError("Camera tokens already carry every frame of a latent; they replace group rays")
        super().set_camera_encoding(camera_encoding, prope, **options)

    @property
    def frame_slots(self):
        """Cameras per token: the camera branch's frame slots (``diffsynth.nvs.camera_branch``), else one."""
        return getattr(self, "branch_frame_slots", 1) if self.camera_encoding == "prope-branch" else 1

    def set_video_context_time(self, context_time):
        """Contexts at the first frame's time ("first", FL2VA's anchor) or on the single-frame slots 5i ("keyframe",
        10-23, where image NVS's keyframe packing puts its views); adapters record "keyframe"."""
        if context_time not in VIDEO_CONTEXT_TIMES:
            raise ValueError(f"Video context time must be one of {VIDEO_CONTEXT_TIMES}")
        self.video_context_time = context_time
        if hasattr(self, "nvs_adapter_config"):
            self.nvs_adapter_config.pop("video_context_time", None)
            self.nvs_adapter_config.update(self.adapter_task_config())

    def enable_group_rays(self):
        """Add the zero-initialized projection for the other frames of each latent's group (idempotent)."""
        if self.camera_encoding in NVS_TOKEN_ENCODINGS:
            raise ValueError("Camera tokens already carry every frame of a latent; they replace group rays")
        if self.camera_normalization != "mean-radius":
            raise ValueError("Group rays normalize cameras by mean radius only")
        dit = self.pipe.dit
        if not hasattr(dit, "video_ray_proj"):
            parameter = next(dit.parameters())
            projection = nn.Linear(GROUP_RAY_DIM, dit.hidden_size, bias=False, device=parameter.device,
                                   dtype=parameter.dtype)
            nn.init.zeros_(projection.weight)
            dit.video_ray_proj = projection
        self.group_rays = True

    @classmethod
    def from_pretrained(cls, context_mode="clean", conditioning_mode="nvs", ref2va_position_mode="zero_temporal",
                        camera_encoding="prope", prope=None, require_vae=True, group_rays=False, **kwargs):
        from ..pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline
        return cls(MiniMaxH3Pipeline.from_pretrained(**kwargs), context_mode=context_mode,
                   conditioning_mode=conditioning_mode, ref2va_position_mode=ref2va_position_mode,
                   camera_encoding=camera_encoding, prope=prope, require_vae=require_vae, group_rays=group_rays)

    def adapter_task_config(self):
        """Adapter metadata that keeps video adapters out of image NVS pipelines and vice versa."""
        config = dict(task="video", video_format=VIDEO_FORMAT)
        if self.group_rays:
            config["group_rays"] = True
        if getattr(self, "video_context_time", "first") != "first":   # earlier video adapters keep their metadata
            config["video_context_time"] = self.video_context_time
        if getattr(self, "latent_camera_frame", "first") != "first":   # 10-26
            config["latent_camera_frame"] = self.latent_camera_frame
        return config

    @staticmethod
    def prepare_training_geometry(sample, *, reference_view=0, text_len=None, camera_encoding="prope", prope=None,
                                  group_rays=False, camera_normalization="mean-radius", camera_depth_factor=DEPTH_FACTOR,
                                  frame_slots=1, context_time="first", view_time="zero", camera_adaln=False,
                                  frame_query_pool=0, frame_query_camera=False, frame_query_grid=0,
                                  latent_camera_frame="first", frame_query_scope="four"):
        """Validate a posed-video sample and build its per-latent camera features on the CPU.

        ``reference_view`` indexes the latent cameras (contexts first); it fixes the frame the scene is
        normalized in, which PRoPE's relative encoding only sees through the translation scale. Depth normalizations
        (10-07) read the sample's ``near_depth`` (``PosedVideoDataset`` near-depth labels) as image NVS does.
        ``frame_slots`` > 1 gives the camera branch every frame's ray transforms (``[latents, tokens, slots, 2, 4,
        4]``), ``context_time`` places the contexts (``build_video_packed``). Pass the pipeline's settings.

        An image NVS sample of joint training (``task="nvs"``) gets image NVS's geometry and packing (``view_time``,
        ``camera_adaln``; its ``reference_view`` indexes its views), marked ``task="nvs"``.
        """
        if sample.get("task") == IMAGE_NVS_TASK:
            if group_rays or camera_encoding == "token":   # frame tokens: image views take one token each
                raise ValueError("Joint image NVS steps take no video group rays or per-view camera tokens")
            geometry = MiniMaxH3NVSPipeline.prepare_training_geometry(
                sample, reference_view=reference_view, text_len=text_len, camera_encoding=camera_encoding, prope=prope,
                camera_adaln=camera_adaln, camera_normalization=camera_normalization,
                camera_depth_factor=camera_depth_factor, view_time=view_time)
            if frame_query_scope == "all":   # 10-27 registers on every frame: an image view is a single-frame latent
                if not frame_query_grid:
                    raise ValueError("Registers on every frame need the register grid")
                count = int(sample["num_context"])
                near_depth = sample.get("near_depth") if camera_normalization in DEPTH_NORMALIZATIONS else None
                geometry.update(frame_query_grid=frame_query_grid, frame_query_scope="all",
                                image_register_matrices=image_register_matrices(
                                    geometry["c2w"], geometry["K"], geometry["height"], geometry["width"],
                                    reference_view, prope, grid=frame_query_grid, normalization=camera_normalization,
                                    num_context=count, near_depth=None if near_depth is None else float(near_depth),
                                    depth_factor=camera_depth_factor))
            return dict(geometry, task=IMAGE_NVS_TASK)
        if camera_adaln:
            raise ValueError("Video NVS has no camera AdaLN rows")
        if context_time not in VIDEO_CONTEXT_TIMES:
            raise ValueError(f"context_time must be one of {VIDEO_CONTEXT_TIMES}")
        images = sample["images"]
        count = int(sample["num_context"])
        frames = len(images) - count
        if count < 1:
            raise ValueError("A video sample needs at least one context frame")
        latents = video_latent_count(frames)
        if len(sample["c2w"]) != len(images) or len(sample["K"]) != len(images):
            raise ValueError("Every context and clip frame needs a camera")
        width, height = images[0].size
        MiniMaxH3NVSPipeline._validate_images(images, height, width)
        c2w = torch.as_tensor(sample["c2w"]).detach().cpu().clone()
        intrinsics = torch.as_tensor(sample["K"]).detach().cpu().clone()
        latent_c2w, latent_k = latent_cameras(c2w, intrinsics, count, frames, latent_camera_frame)
        prope = prope if isinstance(prope, PropeConfig) else PropeConfig.from_dict(prope)
        near_depth = sample.get("near_depth") if camera_normalization in DEPTH_NORMALIZATIONS else None
        near_depth = None if near_depth is None else float(near_depth)
        if camera_normalization != "mean-radius" and (group_rays or camera_encoding == "token"):
            raise ValueError("Group rays and camera tokens normalize cameras by mean radius only")
        rays, prope_matrices = camera_geometry(latent_c2w, latent_k, height, width, reference_view,
                                               camera_encoding, prope, camera_normalization, count, near_depth,
                                               camera_depth_factor,
                                               **frame_slot_cameras(c2w, intrinsics, count, frames, frame_slots))
        geometry = dict(rays=rays, c2w=c2w, K=intrinsics, num_views=len(images), num_context=count,
                        num_frames=frames, num_latents=count + latents, height=height, width=width,
                        reference_view=reference_view, camera_encoding=camera_encoding,
                        prope=prope.as_dict(), prope_matrices=prope_matrices)
        if camera_normalization != "mean-radius":   # mean-radius geometry keeps its keys
            geometry.update(camera_normalization=camera_normalization, near_depth=near_depth,
                            camera_depth_factor=float(camera_depth_factor))
        if frame_slots != 1:
            geometry["frame_slots"] = frame_slots
        if latent_camera_frame != "first":   # 10-26: the native rows of a 4-frame latent are its last frame's
            geometry["latent_camera_frame"] = latent_camera_frame
        if frame_query_pool:   # 10-25 coarse per-frame query rows (diffsynth.nvs.frame_query_tokens)
            geometry.update(frame_query_pool=frame_query_pool, frame_query_matrices=frame_query_matrices(
                c2w, intrinsics, count, frames, height, width, reference_view, prope, pool=frame_query_pool,
                normalization=camera_normalization, near_depth=near_depth, depth_factor=camera_depth_factor,
                grid=frame_query_grid, latent_camera_frame=latent_camera_frame, singles=frame_query_scope == "all"))
            if frame_query_grid:   # 10-26 registers: a fixed grid of cells per frame
                geometry["frame_query_grid"] = frame_query_grid
            if frame_query_scope == "all":   # 10-27: and on every single-frame latent
                geometry["frame_query_scope"] = "all"
            if frame_query_camera:   # 10-25 per-frame camera tokens: each query row's frame camera
                geometry.update(frame_query_camera=True, frame_query_cameras=frame_query_cameras(
                    c2w, intrinsics, count, frames, height, width, reference_view, normalization=camera_normalization,
                    near_depth=near_depth, depth_factor=camera_depth_factor))
        if context_time != "first":
            geometry["context_time"] = context_time
        if camera_encoding == "token":
            if group_rays:
                raise ValueError("Camera tokens already carry every frame of a latent; they replace group rays")
            geometry["camera_tokens"] = camera_token_features(c2w, intrinsics, height, width,
                                                              reference_view=reference_view,
                                                              groups=latent_view_groups(count, frames))
        if camera_encoding == "frame-token":   # every context and clip frame, in packing order
            if group_rays:
                raise ValueError("Camera tokens already carry every frame of a latent; they replace group rays")
            if context_time != "keyframe":
                raise ValueError("Frame tokens find their views by time: video contexts need keyframe times")
            geometry["camera_tokens"] = frame_token_features(
                latent_c2w, c2w, intrinsics, height, width, reference_view=reference_view,
                **frame_normalization(camera_normalization, count, near_depth, camera_depth_factor))
        if group_rays:
            geometry["group_rays"] = group_ray_features(c2w, intrinsics, count, frames, height, width, reference_view)
        if text_len is not None:
            geometry["packed"] = build_video_packed(count, latents, height // NVS_DOWNSAMPLE,
                                                    width // NVS_DOWNSAMPLE, text_len, "cpu",
                                                    camera_encoding in NVS_TOKEN_ENCODINGS, context_time,
                                                    frame_tokens=camera_encoding == "frame-token")
            geometry["text_len"] = text_len
        return geometry

    def geometry_options(self):
        """This pipeline's ``prepare_training_geometry`` keywords (camera encoding, normalization, slots, packing)."""
        options = dict(camera_encoding=self.camera_encoding, prope=self.prope, group_rays=self.group_rays,
                       camera_normalization=self.camera_normalization, camera_depth_factor=self.camera_depth_factor,
                       frame_slots=self.frame_slots, context_time=self.video_context_time, view_time=self.view_time)
        if self.adaln_rows:
            options["camera_adaln"] = self.adaln_density
        if getattr(self, "frame_query_pool", 0):
            options["frame_query_pool"] = self.frame_query_pool
            if getattr(self, "frame_query_camera", False):
                options["frame_query_camera"] = True
            if getattr(self, "frame_query_grid", 0):
                options["frame_query_grid"] = self.frame_query_grid
            if getattr(self, "frame_query_scope", "four") != "four":
                options["frame_query_scope"] = self.frame_query_scope
        if getattr(self, "latent_camera_frame", "first") != "first":
            options["latent_camera_frame"] = self.latent_camera_frame
        return options

    def set_frame_queries(self, pool, start=0, frames=(0, 1, 2, 3), embed=False, branch_only=False,
                          attention_only=False, camera=False, content="latent", time_offset=0., end=0,
                          native_frame0=False, sigma_min=0., native_frame=None, native_checker=False, sparse=False,
                          registers=0, native_branch=True, scope="four"):
        """Per-frame query rows of every 4-frame latent (10-25, ``diffsynth.nvs.frame_query_tokens``); pool 0: none.
        ``start`` K > 0 adds them at block K from their latents' hidden rows (pool 1), ``frames`` which frames get
        them. They need the prope-branch encoding with four frame slots (their cameras go through the branch), or one
        slot with registers (10-26).
        ``embed`` (late queries): a learned per-frame vector (zero start) added to every query row at block K, so a row
        can tell its latent's own rows from its frame-0 copy, which has the same RoPE position (frame 0's time is the
        latent's). ``branch_only`` (pool 1): from block K (0: every block, the query rows starting from their latents'
        input rows) the query rows skip the self-attention and the MLP and only the camera branch updates them
        (``MiniMaxH3DiTBlock.forward_branch_only``). ``attention_only`` (pool 1, likewise from block 0 when start is
        0): the query rows take part in the self-attention and the branch but skip the MLP
        (``MiniMaxH3DiTBlock.forward_attention_only``).
        ``camera`` (10-25, the user's per-frame camera tokens; query rows from block 0): every query row gets its frame's
        camera token added to its input embedding, ``camera_token_mlp`` (the 10-24 frame-token encoder: the frame's
        coarse Plucker rays in the normalized scene frame, zero output layer) of ``frame_query_cameras``. ``content``
        "zero" starts the query rows from a blank input (a zero latent patch) instead of their latent's pooled patch, so
        with ``camera`` a row holds only its frame's camera, as the 09-30 camera tokens did. ``time_offset`` (10-25):
        every query row's RoPE time moves by that many frames (``extend_packed``), 0.5 taking frame 0's rows off their
        latent's rows' position.
        10-25 night (/goal: cheaper late lanes). Late queries may be coarser than the native grid (``start`` > 0 with
        ``pool`` > 1): a lane row starts from the mean of its cell's pool x pool native hidden rows. ``end`` K2 > K
        drops the query rows again at block K2 (the native rows run blocks K2.. alone, as before block K).
        ``native_frame0`` (10-25: the native row is frame 0's computation row; frames without 0): from
        block K the native rows of 4-frame latents read frame 0's camera in every camera-branch slot, and the lanes
        carry the other frames. ``sigma_min`` (10-26): the query rows exist only in forwards at noise levels sigma >=
        sigma_min (training and sampling alike); below it the model runs on the native rows alone.
        ``native_checker`` (10-26, the second consult's checkerboard; no query rows, ``frames`` empty): from block K to
        the end block the native rows of 4-frame latents take one frame each by their position on the latent grid
        (frame 2 * (row % 2) + column % 2), its camera in every camera-branch slot and its RoPE time (the latent's
        time + that many frames); outside the window they are the latent's rows as usual. No row is added.
        ``sparse`` (10-26, /goal: lighter lanes at full resolution): late queries (pool 1) get one lane per 4-frame
        latent instead of one per listed frame, each cell of it at frame ``frames[(row + column) % len(frames)]`` (that
        frame's time and camera, ``frame_query_tokens.sparse_frames``): a third of the lane rows for frames 1,2,3.
        ``registers`` G (10-26, the user's fixed per-frame registers; late queries, pool 1): every listed frame of a
        4-frame latent gets G x G rows on a fixed grid over the image, whatever the resolution: each starts from the
        mean of the native rows under its cell (adaptive bins), sits at the cell's centre in RoPE and looks through
        the ray at the cell's centre (the same normalized image point, so the same ray, at every resolution). At 256
        G = 4 is exactly pool 2. With a one-slot branch (8 heads, one ray per token in both modes) the native rows of a
        4-frame latent are its first frame's and the registers carry frames 1-3.
        ``native_branch`` False (10-27, /goal: one rule for image and video mode): the native rows of a 4-frame latent
        show four frames, so they take no camera: they skip the camera branch (neither read nor written there) and
        every frame's camera enters through its registers (frames 0-3), while every row that shows one frame (a
        single-frame latent, a register) carries that frame's ray. One slot, registers for every frame.
        ``scope`` "all" (10-27, /goal: image and video mode alike): every single-frame latent (contexts, single-frame
        targets, and in image NVS every view) gets one register set too, at its own time and camera (a context's
        registers at its clean timestep). ``native_branch`` "none" then takes every native row off the camera branch:
        the cameras enter only through registers, in both modes. Registers may start at block 0 (``start`` 0: from
        the cell means of the embedded input rows), so they run every block."""
        from .frame_query_tokens import FRAME_QUERY_POOLS
        frames = tuple(int(f) for f in frames)
        if native_checker and (pool != 1 or not start or not end or frames or native_frame0 or native_frame is not None
                               or embed or branch_only or attention_only or camera or time_offset or sigma_min):
            raise ValueError("The native checkerboard takes pool 1, a start and an end block, no query frames and no "
                             "other frame query option")
        if registers and (type(registers) is not int or not 1 <= registers <= 16 or pool != 1 or not frames
                          or sparse or native_checker or embed or branch_only or attention_only or camera
                          or content != "latent" or time_offset):
            raise ValueError("Registers take a grid side in 1..16, pool 1, a start block and their frames, without "
                             "sparse lanes, the checkerboard or another frame query option")
        if sparse and (pool != 1 or not start or not frames or native_checker or time_offset or camera
                       or content != "latent"):
            raise ValueError("Sparse lanes take pool 1, a start block and the frames they cycle through, without the "
                             "checkerboard, a time offset or camera tokens")
        if pool and (pool not in FRAME_QUERY_POOLS or self.camera_encoding != "prope-branch"
                     or self.frame_slots not in (1, 4) or not (frames or native_checker)
                     or sorted(set(frames)) != list(frames) or not set(frames) <= {0, 1, 2, 3} or start < 0):
            raise ValueError(f"Frame queries take a pool in {FRAME_QUERY_POOLS}, increasing frames in 0..3, a start "
                             "block >= 0 and a 1- or 4-slot prope-branch encoding")
        if native_branch not in (True, False, "none") or scope not in ("four", "all"):
            raise ValueError("native_branch is True, False or 'none'; scope is 'four' or 'all'")
        if native_branch is not True and (not registers or self.frame_slots != 1 or frames != (0, 1, 2, 3)
                                          or getattr(self, "latent_camera_frame", "first") != "first"):
            raise ValueError("Native rows off the camera branch take a one-slot branch and registers for frames 0-3")
        if scope == "all" and (not registers or self.frame_slots != 1 or frames != (0, 1, 2, 3) or end):
            raise ValueError("Registers on every frame take a one-slot branch, registers for frames 0-3 and no end")
        if native_branch == "none" and (scope != "all" or start):
            raise ValueError("Native rows all off the camera branch need registers on every frame from block 0")
        if pool and self.frame_slots == 1 and (not registers or native_frame0 or native_frame is not None):
            # 10-26 (user: one ray per token): with one slot every native row of a 4-frame latent already is one
            # frame's (its first, or its last with set_latent_camera_frame); registers carry the frames
            raise ValueError("A one-slot branch takes registers, without native_frame")
        if start and pool > 1 and (embed or branch_only or attention_only):
            raise ValueError("Coarse late queries (start > 0, pool > 1) take full blocks, without the frame embedding")
        if end and not (start and start < end <= len(self.pipe.dit.blocks)):
            raise ValueError("A frame query end block needs late queries and start < end <= the block count")
        if not 0. <= float(sigma_min) < 1. or (sigma_min and not pool):
            raise ValueError("The frame query sigma_min is in [0, 1) and needs query rows")
        if native_frame0:   # 10-26: native_frame generalizes it (native_frame0 is native_frame 0)
            if native_frame not in (None, 0):
                raise ValueError("native_frame0 and another native_frame")
            native_frame = 0
        if native_frame is not None and (native_frame not in (0, 1, 2, 3) or not start or native_frame in frames):
            raise ValueError("native_frame makes the native rows one frame's (0-3): late queries for the other frames")
        if branch_only and attention_only:
            raise ValueError("Frame query rows are branch-only or attention-only, not both")
        if not -1. <= float(time_offset) <= 1. or (time_offset and not pool):
            raise ValueError("The frame query time offset is in [-1, 1] frames and needs query rows")
        if content not in ("latent", "zero"):
            raise ValueError("Frame query content is 'latent' (the latent's pooled patch) or 'zero'")
        if (camera or content != "latent") and (not pool or start or branch_only or attention_only or embed):
            raise ValueError("Frame query camera tokens and blank content take query rows from block 0 (full blocks)")
        if (embed or branch_only or attention_only) and not (pool == 1 and (start or branch_only or attention_only)):
            raise ValueError("The frame query embedding needs late queries (pool 1, a start block, or branch-only "
                             "queries, which also start at block 0 from their latents' input rows)")
        self.frame_query_pool, self.frame_query_start, self.frame_query_frames = int(pool), int(start), frames
        dit = self.pipe.dit
        dit.frame_query_pool, dit.frame_query_start, dit.frame_query_frames = int(pool), int(start), frames
        if embed and not hasattr(dit, "frame_query_embed"):
            parameter = next(dit.parameters())
            dit.frame_query_embed = torch.nn.Parameter(torch.zeros(4, dit.hidden_size, device=parameter.device,
                                                                   dtype=parameter.dtype))
        elif not embed and hasattr(dit, "frame_query_embed"):
            del dit.frame_query_embed
        self.frame_query_embed = bool(embed)
        self.frame_query_branch_only = dit.frame_query_branch_only = bool(branch_only)
        self.frame_query_attention_only = dit.frame_query_attention_only = bool(attention_only)
        if camera:   # float32 and trainable, as configure_training leaves every adapter parameter
            from .camera_tokens import enable_camera_tokens
            enable_camera_tokens(dit, frame=True).float().requires_grad_(True)
        elif getattr(dit, "frame_query_camera", False) and hasattr(dit, "camera_token_mlp"):
            del dit.camera_token_mlp
        self.frame_query_camera = dit.frame_query_camera = bool(camera)
        self.frame_query_content = dit.frame_query_content = content
        self.frame_query_time_offset = dit.frame_query_time_offset = float(time_offset)
        self.frame_query_end = dit.frame_query_end = int(end)
        self.frame_query_native_frame = dit.frame_query_native_frame = native_frame
        self.frame_query_sigma_min = dit.frame_query_sigma_min = float(sigma_min)
        self.frame_query_native_checker = dit.frame_query_native_checker = bool(native_checker)
        self.frame_query_sparse = dit.frame_query_sparse = bool(sparse)
        self.frame_query_grid = dit.frame_query_grid = int(registers)
        self.frame_query_native_branch = dit.frame_query_native_branch = native_branch
        self.frame_query_scope = scope
        dit.frame_query_register_all = scope == "all"

    def set_latent_camera_frame(self, which):
        """10-26 (registers, one-slot branch): the frame whose camera the native rows of a 4-frame latent read,
        "first" (default; its RoPE time's frame) or "last" (the frame its content is closest to, 10-07 VAE bound),
        with registers for the other frames. A one-slot branch only: four slots already give each frame its camera."""
        if which not in ("first", "last"):
            raise ValueError("The latent camera frame is 'first' or 'last'")
        if which != "first" and (self.camera_encoding != "prope-branch" or self.frame_slots != 1):
            raise ValueError("The last-frame latent camera needs a one-slot prope-branch encoding")
        if which != "first" and not getattr(self, "frame_query_native_branch", True):
            raise ValueError("Native rows off the camera branch carry no frame's camera")
        self.latent_camera_frame = which

    def frame_query_config(self):
        """The adapter metadata of the frame queries (None without them); default start/frames keep the 10-25
        pool-only record."""
        if not getattr(self, "frame_query_pool", 0):
            return None
        config = dict(pool=self.frame_query_pool, version=1)
        if self.frame_query_start:
            config["start"] = self.frame_query_start
        if self.frame_query_frames != (0, 1, 2, 3):
            config["frames"] = list(self.frame_query_frames)
        if getattr(self, "frame_query_embed", False):
            config["embed"] = True
        if getattr(self, "frame_query_branch_only", False):
            config["branch_only"] = True
        if getattr(self, "frame_query_attention_only", False):
            config["attention_only"] = True
        if getattr(self, "frame_query_camera", False):
            config["camera"] = True
        if getattr(self, "frame_query_content", "latent") != "latent":
            config["content"] = self.frame_query_content
        if getattr(self, "frame_query_time_offset", 0.):
            config["time_offset"] = self.frame_query_time_offset
        if getattr(self, "frame_query_end", 0):
            config["end"] = self.frame_query_end
        native_frame = getattr(self, "frame_query_native_frame", None)
        if native_frame == 0:   # the 10-25 record
            config["native_frame0"] = True
        elif native_frame is not None:
            config["native_frame"] = native_frame
        if getattr(self, "frame_query_sigma_min", 0.):
            config["sigma_min"] = self.frame_query_sigma_min
        if getattr(self, "frame_query_native_checker", False):
            config["native_checker"] = True
        if getattr(self, "frame_query_sparse", False):
            config["sparse"] = True
        if getattr(self, "frame_query_grid", 0):
            config["registers"] = self.frame_query_grid
        if getattr(self, "frame_query_native_branch", True) is not True:
            config["native_branch"] = self.frame_query_native_branch
        if getattr(self, "frame_query_scope", "four") != "four":
            config["scope"] = self.frame_query_scope
        return config

    def encode_clip(self, frames, **vae_kwargs):
        if self.pipe.video_vae is None:
            raise ValueError("This pipeline was loaded without a VAE")
        return encode_video_clip(self.pipe, frames, **vae_kwargs)

    @torch.no_grad()
    def prepare_training_sample(self, sample, *, prompt="", text_embedding=None, reference_view=0, geometry=None,
                                reference_features=None, clean_latents=None, **vae_kwargs):
        """Encode contexts as image latents and the clip as native video latents, contexts first.

        An image NVS sample of joint training (``task="nvs"``) is prepared exactly as image NVS prepares it.
        """
        if sample.get("task") == IMAGE_NVS_TASK:
            if geometry is not None and geometry.get("task") != IMAGE_NVS_TASK:
                raise ValueError("Precomputed geometry does not belong to this image NVS sample")
            if self.group_rays:
                raise ValueError("Joint image NVS steps take no video group rays")
            return MiniMaxH3NVSPipeline.prepare_training_sample(
                self, sample, prompt=prompt, text_embedding=text_embedding, reference_view=reference_view,
                geometry=geometry, reference_features=reference_features, clean_latents=clean_latents, **vae_kwargs)
        if geometry is not None and geometry.get("task") == IMAGE_NVS_TASK:
            raise ValueError("Precomputed geometry belongs to an image NVS sample")
        if reference_features is not None or clean_latents is not None:
            raise ValueError("Video NVS encodes its views locally")
        images = sample["images"]
        if geometry is None:
            geometry = self.prepare_training_geometry(sample, reference_view=reference_view, **self.geometry_options())
        elif (geometry["reference_view"] != reference_view or geometry["num_views"] != len(images)
              or geometry["num_context"] != int(sample["num_context"])
              or (geometry["width"], geometry["height"]) != images[0].size
              or not torch.equal(geometry["c2w"], torch.as_tensor(sample["c2w"]).detach().cpu())
              or not torch.equal(geometry["K"], torch.as_tensor(sample["K"]).detach().cpu())):
            raise ValueError("Precomputed geometry does not belong to this sample")
        if (geometry.get("camera_encoding") != self.camera_encoding
                or geometry.get("prope") != self.prope.as_dict()
                or geometry.get("frame_slots", 1) != self.frame_slots):
            raise ValueError("Precomputed geometry uses a different camera encoding")
        if (geometry.get("camera_normalization", "mean-radius") != self.camera_normalization
                or (self.camera_normalization != "mean-radius"
                    and geometry.get("camera_depth_factor") != self.camera_depth_factor)
                or (self.camera_normalization in DEPTH_NORMALIZATIONS and geometry.get("near_depth") != (
                    None if sample.get("near_depth") is None else float(sample["near_depth"])))):
            raise ValueError("Precomputed geometry uses a different camera normalization")
        if geometry.get("context_time", "first") != self.video_context_time:
            raise ValueError("Precomputed geometry places the contexts at other times")
        count = geometry["num_context"]
        batched = vae_kwargs.pop("batched", True)
        context = self.encode_views(images[:count], batched=batched, **vae_kwargs)
        clip = self.encode_clip(images[count:], **vae_kwargs)
        if context.shape[-2:] != clip.shape[-2:]:
            raise ValueError("Context and clip latents must share one spatial grid")
        clean = torch.cat((context, clip), dim=2)
        condition = make_nvs_condition(context, clean.shape[2], geometry["rays"])
        if self.group_rays:
            if "group_rays" not in geometry:
                raise ValueError("This pipeline needs group rays; prepare the geometry with group_rays=True")
            condition = torch.cat((condition, group_ray_condition(geometry["group_rays"]).to(condition)), dim=1)
        prompt_embeds = self._prompt(prompt, text_embedding)
        if geometry.get("latent_camera_frame", "first") != getattr(self, "latent_camera_frame", "first"):
            raise ValueError("Prepare the geometry with this pipeline's latent camera frame (geometry_options)")
        packed = geometry.get("packed")
        if packed is not None and geometry.get("text_len") == len(prompt_embeds):
            packed = MiniMaxH3Unit_PackedSequenceBuilder._to_device(packed, self.pipe.device)
        else:
            packed = build_video_packed(count, clip.shape[2], *clip.shape[-2:], len(prompt_embeds), self.pipe.device,
                                        self.camera_encoding in NVS_TOKEN_ENCODINGS, self.video_context_time,
                                        frame_tokens=self.camera_encoding == "frame-token")
        if getattr(self, "frame_query_pool", 0):   # 10-25: the query rows' cameras travel with the packing
            if (geometry.get("frame_query_pool") != self.frame_query_pool
                    or geometry.get("frame_query_grid", 0) != getattr(self, "frame_query_grid", 0)
                    or geometry.get("frame_query_scope", "four") != getattr(self, "frame_query_scope", "four")):
                raise ValueError("Prepare the geometry with this pipeline's frame queries (geometry_options)")
            packed = dict(packed, frame_query_matrices=geometry["frame_query_matrices"].to(self.pipe.device))
            if getattr(self, "frame_query_scope", "four") == "all":   # 10-27 registers on every frame
                packed["register_singles"] = tuple(register_single_views(count, len(images) - count))
            if getattr(self, "frame_query_camera", False):
                if "frame_query_cameras" not in geometry:
                    raise ValueError("Prepare the geometry with this pipeline's frame query cameras (geometry_options)")
                packed["frame_query_cameras"] = geometry["frame_query_cameras"].to(self.pipe.device)
        extra = {}
        if getattr(self, "video_pixel_loss_weight", 0.):   # 10-24, diffsynth.nvs.video_pixel_loss; video steps only
            extra = dict(video_pixel_loss_weight=self.video_pixel_loss_weight,
                         video_pixel_loss_window=self.video_pixel_loss_window,
                         **({"video_pixel_loss_blur": self.video_pixel_loss_blur}
                            if getattr(self, "video_pixel_loss_blur", 0.) else {}))
        if getattr(self, "video_phase_loss_weight", 0.):   # 10-24, diffsynth.nvs.video_phase_loss; video steps only
            K = torch.as_tensor(sample["K"], dtype=torch.float32)
            if K.shape != (len(images), 3, 3):
                raise ValueError("The phase loss needs one 3x3 K per view")
            extra.update(video_phase_loss_weight=self.video_phase_loss_weight,
                         video_phase_loss_window=self.video_phase_loss_window,
                         video_phase_frames=video_frames_to_tensor(self.pipe, images[count:])[0],
                         video_phase_K=K[count:])
        if getattr(self, "frame_supervision_weight", 0.):   # 10-25 direct per-frame supervision (phase_readout)
            from .video_phase_loss import latent_groups
            groups = latent_groups(len(images) - count)
            if len(groups) != len(packed.get("four_frame_latents", ())):
                raise ValueError("The frame loss needs every 4-frame target latent of a 17n + 5 frame clip")
            frames = [images[count + first + k] for first, *_ in groups for k in range(4)]
            with torch.no_grad():
                extra.update(frame_supervision_weight=self.frame_supervision_weight,
                             frame_supervision_mode=getattr(self, "frame_supervision_mode", "latent"),
                             frame_supervision_sigma_min=getattr(self, "frame_supervision_sigma_min", 0.),
                             frame_image_latents=self.encode_views(frames, batched=batched, **vae_kwargs))
        return self._with_camera(dict(clean_latents=clean, num_context=count, nvs_condition=condition,
                                      prompt_embeds=prompt_embeds, packed=packed, **extra), geometry)

    def _group_packed(self, view_counts, latent_h, latent_w, text_len):
        raise ValueError("Video NVS forwards each scene separately")

    def set_scene_packing(self, video=False, image=False):
        """10-28: pack the scenes of a ``training_loss`` call into one DiT forward as independent attention segments,
        as image NVS packs scenes: ``video`` a video step's clips (each with its own context count, latent count and
        text, ``pack_video_scenes``; each clip's registers inside its own segment), ``image`` a joint image step's
        scenes (``build_nvs_packed_group``; 11-04: with registers on every view, ``pack_image_register_scenes``). Off (the default) every scene of a list runs its own forward. Losses are
        averaged per scene either way, so a packed forward computes the separate forwards' loss and gradient. Call it
        after the frame queries, the phase readout and lane distillation are set: their one-scene paths raise."""
        dit = self.pipe.dit
        if video:
            if self.camera_encoding in NVS_TOKEN_ENCODINGS:
                raise ValueError("Camera rows of the token encodings take one clip per forward")
            if getattr(self, "frame_query_pool", 0) and (
                    not (self.frame_query_start or getattr(self, "frame_query_grid", 0))
                    or getattr(self, "frame_query_sparse", False) or getattr(self, "frame_query_native_checker", False)
                    or getattr(self, "frame_query_branch_only", False)
                    or getattr(self, "frame_query_attention_only", False)
                    or getattr(self, "frame_query_camera", False) or getattr(self, "frame_query_sigma_min", 0.)):
                raise ValueError("Packed clips take late query rows or registers in full blocks (no block-0 lanes, "
                                 "sparse lanes, checkerboard, branch-/attention-only lanes, camera tokens or sigma gate)")
            if getattr(dit, "phase_readout", None) is not None or getattr(self, "lane_distill", None):
                raise ValueError("The phase readout and lane distillation read one clip per forward")
        self.pack_scenes = frozenset(name for name, on in (("video", video), ("image", image)) if on)

    def _pack_scenes(self, scenes, view_counts, latent_h, latent_w):
        """``set_scene_packing``'s layouts: clips through ``pack_video_scenes``, joint image scenes as image NVS (11-04:
        with registers on every view through ``pack_image_register_scenes``)."""
        if "img_frame_times" in scenes[0]["packed"]:
            return pack_video_scenes([scene["packed"] for scene in scenes], view_counts)
        group = MiniMaxH3NVSPipeline._group_packed(self, view_counts, latent_h, latent_w,
                                                   [len(scene["prompt_embeds"]) for scene in scenes])
        if any("frame_query_matrices" in scene["packed"] for scene in scenes):
            return pack_image_register_scenes(group, [scene["packed"] for scene in scenes], view_counts)
        return group

    @torch.no_grad()
    def generate(self, images, c2w, intrinsics, *, num_frames, height, width, prompt="", text_embedding=None,
                 reference_view=0, num_inference_steps=30, seed=42, shift=None,
                 tiled=True, tile_size=256, tile_overlap=64, noise=None, return_latents=False, near_depth=None,
                 camera_guidance=1.0, guidance_until=1.0, start_sigma=None, init_frames=None):
        """Generate the T-frame clip that follows ``c2w[M:]`` given M posed context images.

        ``c2w``/``intrinsics`` hold the M context cameras followed by all T clip cameras. ``shift`` sets
        the sampler's flow shift (None keeps the scheduler default; native H3 video uses 12). ``near_depth``: the
        contexts' near depth in pose units, reduced as the adapter's ``camera_depth_reduce`` (depth normalizations).
        An adapter that puts these cameras in near-depth units needs it (10-24): without it ``normalize_cameras`` falls
        back to LagerNVS's scale, a unit video training never uses (PosedVideoDataset drops unlabelled clips).

        ``camera_guidance`` w != 1 (10-24, "prope-branch" adapters; meant for those trained with run.py
        --video-camera-dropout, ``trained_with_camera_dropout``) adds a pass without the camera branches
        (``camera_branch_off``; the contexts stay) to each of the leading ``guidance_until`` fraction of the steps, which
        then use ``free + w * (cond - free)``. w = 1 runs exactly the one pass per step it always did.

        ``start_sigma`` with ``init_frames`` (10-25, ``generate_hybrid``'s video stage; also a diagnostic, used 10-29 by
        traj_worker_uv --start-sigma): run only the steps with sigma <= it, from the ``num_frames`` PIL frames
        ``init_frames`` encoded as one clip and noised with this seed's noise to the first kept sigma, ``(1 - s) z + s eps``.
        """
        if num_inference_steps < 1:
            raise ValueError("Need positive inference steps")
        camera_guidance = float(camera_guidance)
        if not (np.isfinite(camera_guidance) and camera_guidance >= 0 and 0 <= guidance_until <= 1):
            raise ValueError("camera_guidance must be finite and >= 0, guidance_until in [0, 1]")
        if camera_guidance != 1 and self.camera_encoding != "prope-branch":
            raise ValueError("Video camera guidance drops the camera branches: it needs a prope-branch adapter")
        self._validate_images(images, height, width)
        count = len(images)
        if near_depth is None and (self.camera_normalization in ("depth", "depth-last") or
                                   self.camera_normalization in ("lager-depth", "lager-depth-last") and count == 1):
            raise ValueError(f"This adapter puts cameras in near-depth units ({self.camera_normalization!r}, x"
                             f"{self.camera_depth_factor}): pass near_depth, the contexts' near depth in pose units "
                             f"reduced by {self.camera_depth_reduce!r} (diffsynth.nvs.cameras.reduce_near_depths)")
        latents_t = video_latent_count(num_frames)
        latent_c2w, latent_k = latent_cameras(c2w, intrinsics, count, num_frames,
                                              getattr(self, "latent_camera_frame", "first"))
        if self.camera_normalization != "mean-radius" and self.group_rays:
            raise ValueError("Group rays normalize cameras by mean radius only")
        rays, prope_matrices = self._camera_geometry(
            latent_c2w, latent_k, height, width, reference_view, num_context=count,
            near_depth=near_depth if self.camera_normalization in DEPTH_NORMALIZATIONS else None,
            **frame_slot_cameras(c2w, intrinsics, count, num_frames, self.frame_slots))
        if self.camera_encoding == "frame-token" and self.video_context_time != "keyframe":
            raise ValueError("Frame tokens find their views by time: video contexts need keyframe times")
        camera_tokens = self._camera_tokens(
            c2w, intrinsics, height, width, reference_view, groups=latent_view_groups(count, num_frames),
            view_c2w=latent_c2w, num_context=count,
            near_depth=near_depth if self.camera_normalization in DEPTH_NORMALIZATIONS else None)
        vae_kwargs = dict(tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
        context_latents = self.encode_views(images, **vae_kwargs)
        total = count + latents_t
        condition = make_nvs_condition(context_latents, total, rays)
        if self.group_rays:
            extra = group_ray_features(c2w, intrinsics, count, num_frames, height, width, reference_view)
            condition = torch.cat((condition, group_ray_condition(extra).to(condition)), dim=1)
        prompt_embeds = self._prompt(prompt, text_embedding)
        h, w = context_latents.shape[-2:]
        inputs = dict(prompt_embeds=prompt_embeds, nvs_condition=condition,
                      packed=build_video_packed(count, latents_t, h, w, len(prompt_embeds), self.pipe.device,
                                                camera_tokens is not None, self.video_context_time,
                                                frame_tokens=self.camera_encoding == "frame-token"))
        if prope_matrices is not None:
            inputs["prope_matrices"] = prope_matrices.to(self.pipe.device)
        if getattr(self, "frame_query_pool", 0):   # 10-25 coarse per-frame query rows
            inputs["packed"] = dict(inputs["packed"], frame_query_matrices=frame_query_matrices(
                c2w, intrinsics, count, num_frames, height, width, reference_view, self.prope,
                pool=self.frame_query_pool, normalization=self.camera_normalization,
                near_depth=near_depth if self.camera_normalization in DEPTH_NORMALIZATIONS else None,
                depth_factor=self.camera_depth_factor, grid=getattr(self, "frame_query_grid", 0),
                latent_camera_frame=getattr(self, "latent_camera_frame", "first"),
                singles=getattr(self, "frame_query_scope", "four") == "all").to(self.pipe.device))
            if getattr(self, "frame_query_scope", "four") == "all":   # 10-27 registers on every frame
                inputs["packed"]["register_singles"] = tuple(register_single_views(count, num_frames))
            if getattr(self, "frame_query_camera", False):
                inputs["packed"]["frame_query_cameras"] = frame_query_cameras(
                    c2w, intrinsics, count, num_frames, height, width, reference_view,
                    normalization=self.camera_normalization,
                    near_depth=near_depth if self.camera_normalization in DEPTH_NORMALIZATIONS else None,
                    depth_factor=self.camera_depth_factor).to(self.pipe.device)
        if camera_tokens is not None:
            inputs["camera_tokens"] = camera_tokens
            if self.camera_encoding == "token":   # frame tokens are bound by time, not view ids
                inputs["view_ids"] = draw_view_ids(total, torch.Generator().manual_seed(seed))
        noise_shape = (1, NVS_LATENT_CHANNELS, total, h, w)
        if noise is not None and (tuple(noise.shape) != noise_shape or not torch.isfinite(noise).all()):
            raise ValueError(f"noise must be finite with shape {noise_shape}")
        pipe = self.pipe
        scheduler = FlowMatchScheduler("MiniMax-H3")
        scheduler.set_timesteps(num_inference_steps, **({} if shift is None else dict(shift=shift)))
        latents = (pipe.generate_noise(noise_shape, seed=seed) if noise is None else
                   noise.to(device=pipe.device, dtype=pipe.torch_dtype).clone())
        if (start_sigma is None) != (init_frames is None):
            raise ValueError("start_sigma and init_frames go together")
        if start_sigma is not None:
            keep = scheduler.sigmas <= float(start_sigma) + 1e-6
            if not bool(keep.any()) or len(init_frames) != num_frames:
                raise ValueError("start_sigma leaves no step, or init_frames does not cover the clip")
            scheduler.sigmas, scheduler.timesteps = scheduler.sigmas[keep], scheduler.timesteps[keep]
            start = float(scheduler.sigmas[0])
            clip = encode_video_clip(pipe, init_frames, **vae_kwargs).to(latents)
            if clip.shape[2] != latents_t:
                raise ValueError(f"init_frames encode to {clip.shape[2]} latents, the clip has {latents_t}")
            latents[:, :, count:] = ((1 - start) * clip + start * latents[:, :, count:]).to(latents.dtype)
        context_noise = latents[:, :, :count].clone()
        context_kwargs = self._context_kwargs(count)
        guided_steps = int(round(guidance_until * len(scheduler.timesteps))) if camera_guidance != 1 else 0
        pipe.load_models_to_device(["dit"])
        for step, timestep in enumerate(scheduler.timesteps):
            sigma = timestep.to(device=latents.device, dtype=latents.dtype) / 1000
            if self.context_mode == "clean":
                latents[:, :, :count] = context_latents
            else:
                latents[:, :, :count] = (1 - sigma) * context_latents + sigma * context_noise
            prediction = model_fn_minimax_h3_nvs(pipe.dit, latents, timestep, **inputs, **context_kwargs)
            if step < guided_steps:
                previous = getattr(pipe.dit, "camera_branch_off", False)
                pipe.dit.camera_branch_off = True
                try:
                    free = model_fn_minimax_h3_nvs(pipe.dit, latents, timestep, **inputs, **context_kwargs)
                finally:
                    pipe.dit.camera_branch_off = previous
                prediction = free + camera_guidance * (prediction - free)
            latents = scheduler.step(prediction, timestep, latents)
        frames = decode_video_clip(pipe, latents[:, :, count:], **vae_kwargs)
        pipe.load_models_to_device([])
        if len(frames) != num_frames:
            raise ValueError(f"Decoded {len(frames)} frames, expected {num_frames}")
        return (frames, latents[:, :, count:]) if return_latents else frames

    def generate_hybrid(self, images, c2w, intrinsics, *, num_frames, height, width, switch_sigma,
                        num_inference_steps=50, shift=None, max_views=8, seed=42, near_depth=None, prompt="",
                        text_embedding=None, reference_view=0, tiled=True, tile_size=256, tile_overlap=64):
        """Image mode for the high-noise steps, native video mode for the rest (10-25; the 10-11 hybrid sampler,
        cache/vaecomp-20261011/FINDINGS.md, on one adapter trained in both layouts).

        Steps with sigma > ``switch_sigma`` run this adapter's image mode (``MiniMaxH3NVSPipeline.generate``: every
        clip frame its own single-frame latent, the adapter's view times, all contexts in every call) in calls of at
        most ``max_views`` views, the clip frames in order; call k draws its noise from seed ``seed + 1000 k``. The last
        kept step returns the decoded x0 estimates, and the video mode runs the remaining steps from them
        (``generate(start_sigma=..., init_frames=...)``, seed ``seed``). Both stages use one ``num_inference_steps`` grid
        with flow shift ``shift``. ``switch_sigma`` <= 0 is pure image mode with the same calls (the frames decoded one
        by one, no video stage). Returns the ``num_frames`` target frames.
        """
        count = len(images)
        c2w, intrinsics = np.asarray(c2w), np.asarray(intrinsics)
        if len(c2w) != count + num_frames or len(intrinsics) != len(c2w):
            raise ValueError("Cameras must describe the contexts followed by every clip frame")
        room = int(max_views) - count
        if room < 1:
            raise ValueError("max_views must exceed the context count")
        image_only = float(switch_sigma) <= 0
        vae_kwargs = dict(tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
        frames = []
        for call, offset in enumerate(range(0, num_frames, room)):
            ids = list(range(count)) + list(range(count + offset, count + min(num_frames, offset + room)))
            out = MiniMaxH3NVSPipeline.generate(
                self, images, c2w[ids], intrinsics[ids], height=height, width=width, prompt=prompt,
                text_embedding=text_embedding, reference_view=reference_view, num_inference_steps=num_inference_steps,
                seed=seed + 1000 * call, sampling_shift=shift, near_depth=near_depth,
                stop_sigma=None if image_only else switch_sigma, **vae_kwargs)
            frames.extend(out[count:])
        if image_only:
            return frames
        return self.generate(images, c2w, intrinsics, num_frames=num_frames, height=height, width=width, prompt=prompt,
                             text_embedding=text_embedding, reference_view=reference_view,
                             num_inference_steps=num_inference_steps, seed=seed, shift=shift, near_depth=near_depth,
                             start_sigma=switch_sigma, init_frames=frames, **vae_kwargs)
