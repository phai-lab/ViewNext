"""Cameras as tokens for the MiniMax-H3 NVS transformer.

Every view (an image, or one H3 video latent) gets one camera token: the coarse Plucker rays of its
frames (``camera_token_features``) through a small MLP. The token sits right before its view's visual
rows, ``[text | cam_0 view_0 | cam_1 view_1 | ... | pad]``, so each view is one contiguous block. It takes
part in full attention like a text token (text-modality AdaLN, the scene timestep), and its outputs are
discarded. Token order in the sequence does not change full attention; the layout keeps views sliceable.

Views can share native RoPE positions (image NVS puts every view at time zero; video contexts share the
first frame's time), so a token is bound to its view by a view axis instead: the head channels outside
native RoPE (96-128 in H3, where camera PRoPE would act) are rotated for queries and keys by
``view_id * inv_freq``, as RoPE on a fourth axis. A view's visual rows and its camera token share one id
and meet at relative angle zero. Each scene draws distinct random ids from 1..CAMERA_TOKEN_VIEW_IDS, so
views stay unordered; text and padding keep id 0. Equal ids everywhere leave attention unchanged.

Frame tokens (camera encoding "frame-token", 10-24, user: "camera用token表示？每个latent配四个camera token？同时时间编码用
精确的frame"; no UCPE, no additive rays). Every frame gets its own token: a context or image view one, a one-frame video
latent one, a four-frame latent four, each the frame's absolute camera (``frame_token_features``: its coarse rays in the
run's normalized scene frame) through ``CameraTokenEncoder(in_features=FRAME_TOKEN_DIM)``. A view's frame tokens sit
right before its visual rows, ``[text | cam_0 view_0 | cam_1a cam_1b cam_1c cam_1d view_1 | ...]``, and are bound to
their frames by native RoPE time alone: frame ``p`` of a latent takes the latent's time plus ``p`` H3 frame steps
(``FRAME_TIME_STEP``, the native grid's 5/3 per frame), so the four frames of a latent sit at its time, +5/3, +10/3
and +5, where H3's video grid would put those frames; no view axis (``view_ids``). Views must then have distinct times
(keyframe packing).
"""

import torch
import torch.nn.functional as F
from torch import nn

from .cameras import (CAMERA_TOKEN_DIM, CAMERA_TOKEN_GRID, CAMERA_TOKEN_SLOT_DIM, CAMERA_TOKEN_SLOTS,
                      FRAME_TOKEN_DIM)

CAMERA_TOKEN_WIDTH = 1024     # MLP hidden width; a frame's pinhole camera has about ten degrees of freedom
CAMERA_TOKEN_VIEW_IDS = 64    # view-axis ids per scene; a 73-frame clip has 22 latents plus up to 8 contexts
CAMERA_TOKEN_TEXT_TAG = 1     # H3 AdaLN modality of the camera rows: text, the pretrained condition tokens
# Learning-rate multiplier of camera_token_mlp in training. At the base rate the camera pathway starts at a random
# step, from 5k to never within 20k (09-30), and results vary widely across seeds; at 10x it starts near 3k.
CAMERA_TOKEN_LR_SCALE = 10.
FRAME_TIME_STEP = 5. / 3.    # H3's native video time per frame (MiniMaxH3Unit_PackedSequenceBuilder._FRAME_RESCALE)


def camera_token_spec():
    """Adapter metadata fixing the camera-token input layout, encoder width and view ids."""
    return dict(grid=CAMERA_TOKEN_GRID, slots=CAMERA_TOKEN_SLOTS, width=CAMERA_TOKEN_WIDTH,
                view_ids=CAMERA_TOKEN_VIEW_IDS)


def frame_token_spec():
    """Adapter metadata of frame tokens: one absolute camera per frame, bound by its exact frame time."""
    return dict(kind="frame", version=1, grid=CAMERA_TOKEN_GRID, width=CAMERA_TOKEN_WIDTH, time="frame",
                time_step=FRAME_TIME_STEP)


class CameraTokenEncoder(nn.Module):
    """``[views, CAMERA_TOKEN_DIM]`` ray inputs to ``[views, hidden]`` camera tokens.

    The output layer starts at zero, so every camera token starts as the same blank token. Input
    columns of slots 1-3 also start at zero: images only fill slot 0, so those columns get no gradient
    in image training, and an image adapter starts video training with them unused.
    """

    def __init__(self, hidden_size, width=CAMERA_TOKEN_WIDTH, device=None, dtype=None, in_features=CAMERA_TOKEN_DIM):
        super().__init__()
        self.proj_in = nn.Linear(in_features, width, device=device, dtype=dtype)
        self.proj_out = nn.Linear(width, hidden_size, device=device, dtype=dtype)
        if in_features == CAMERA_TOKEN_DIM:   # per-view tokens; frame tokens (FRAME_TOKEN_DIM) hold one frame each
            with torch.no_grad():
                self.proj_in.weight[:, CAMERA_TOKEN_SLOT_DIM:] = 0
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    @property
    def frame_tokens(self):
        """One token per frame (frame tokens) rather than per view."""
        return self.proj_in.in_features == FRAME_TOKEN_DIM

    def forward(self, features):
        return self.proj_out(F.silu(self.proj_in(features)))


def enable_camera_tokens(dit, *, device=None, dtype=None, frame=False):
    """Attach ``camera_token_mlp`` to the DiT (idempotent per kind; ``frame``: frame tokens' one-frame input replaces
    a per-view encoder and vice versa); it stays resident when H3 is offloaded."""
    in_features = FRAME_TOKEN_DIM if frame else CAMERA_TOKEN_DIM
    existing = getattr(dit, "camera_token_mlp", None)
    if existing is None or existing.proj_in.in_features != in_features:
        parameter = next(dit.parameters())
        dit.camera_token_mlp = CameraTokenEncoder(dit.hidden_size, device=device or parameter.device,
                                                  dtype=dtype or parameter.dtype, in_features=in_features)
    return dit.camera_token_mlp


def insert_camera_rows(packed, rows_per_view, frames_per_view=None):
    """Put one camera row before every view's visual rows of a single-scene layout.

    ``packed`` is ``[text | visual rows | pad]`` with the visual rows view by view (H3's FL2VA packing
    without audio). Text and visual rows keep their positions and tags. A camera row takes its view's
    time, the mean spatial position of its view's rows and the text modality tag. ``row_view`` maps
    every row to its view, -1 for text and padding.

    ``frames_per_view`` (frame tokens, 10-24) gives view ``v`` that many camera rows instead, frame ``p`` at the view's
    time plus ``p * FRAME_TIME_STEP``; ``camera_pos`` then lists every frame's row, view by view and in frame order.
    """
    from ..pipelines.minimax_h3_audio_video import MiniMaxH3Unit_PackedSequenceBuilder
    text_pos, img_pos = packed["text_pos"].long(), packed["img_pos"].long()
    text_len, used = len(text_pos), int(packed["cu_seqlens"][1])
    views, rest = divmod(len(img_pos), rows_per_view)
    if (rest or not views or len(packed["audio_pos"]) or not torch.equal(text_pos, torch.arange(text_len))
            or not torch.equal(img_pos, torch.arange(text_len, used))):
        raise ValueError("Camera rows need a single [text | visual rows] layout of whole views")
    positions = packed["img_position_ids"][0]
    view_positions = positions[img_pos].view(views, rows_per_view, 3)
    if not torch.equal(view_positions[..., 0], view_positions[:, :1, 0].expand(-1, rows_per_view)):
        raise ValueError("Every view's visual rows must share one time position")
    counts = torch.ones(views, dtype=torch.long) if frames_per_view is None else torch.as_tensor(
        [int(count) for count in frames_per_view], dtype=torch.long)
    if len(counts) != views or bool((counts < 1).any()):
        raise ValueError("Give every view at least one camera row")
    cameras = int(counts.sum())
    seq_len = MiniMaxH3Unit_PackedSequenceBuilder()._aligned_seq_len(used + cameras)
    starts = text_len + torch.cumsum(counts + rows_per_view, 0) - counts - rows_per_view   # each view's first row
    owner = torch.arange(views).repeat_interleave(counts)   # the view of every camera row
    frame = torch.arange(cameras) - (torch.cumsum(counts, 0) - counts).repeat_interleave(counts)
    camera_pos = starts[owner] + frame
    visual_pos = ((starts + counts)[:, None] + torch.arange(rows_per_view)).reshape(-1)
    new_positions = positions.new_zeros(seq_len, 3)
    tags = torch.full((seq_len,), -1, dtype=torch.long)
    row_view = torch.full((seq_len,), -1, dtype=torch.long)
    new_positions[:text_len], tags[:text_len] = positions[:text_len], packed["token_tags"][:text_len]
    new_positions[visual_pos], tags[visual_pos] = positions[img_pos], packed["token_tags"][img_pos]
    new_positions[camera_pos, 0] = view_positions[owner, 0, 0] + frame.to(positions.dtype) * FRAME_TIME_STEP
    new_positions[camera_pos, 1:] = view_positions[..., 1:].mean(dim=1)[owner]
    tags[camera_pos] = CAMERA_TOKEN_TEXT_TAG
    row_view[camera_pos] = owner
    row_view[visual_pos] = torch.arange(views).repeat_interleave(rows_per_view)
    return {
        "img_pos": visual_pos, "audio_pos": torch.empty(0, dtype=torch.long), "text_pos": text_pos,
        "camera_pos": camera_pos, "row_view": row_view, "img_position_ids": new_positions[None], "token_tags": tags,
        "cu_seqlens": torch.tensor([0, used + cameras, seq_len], dtype=torch.int32), "seq_len": seq_len,
        "max_seqlen": used + cameras,
    }


def draw_view_ids(count, generator=None):
    """Distinct random view-axis ids in ``1..CAMERA_TOKEN_VIEW_IDS`` for one scene's views, on the CPU."""
    if not 1 <= count <= CAMERA_TOKEN_VIEW_IDS:
        raise ValueError(f"Camera tokens support 1 to {CAMERA_TOKEN_VIEW_IDS} views per scene")
    return torch.randperm(CAMERA_TOKEN_VIEW_IDS, generator=generator)[:count] + 1


def row_view_ids(row_view, view_ids):
    """Per-row view-axis ids: every row takes its view's id; text and padding rows take zero.

    ``row_view`` indexes the views of all packed scenes in order; ``view_ids`` holds one id tensor per scene.
    Training and generation draw distinct ids; equal ids unbind the camera tokens from their views.
    """
    ids = [torch.as_tensor(scene_ids).reshape(-1) for scene_ids in view_ids]
    if any(bool((scene_ids < 1).any()) for scene_ids in ids):
        raise ValueError("View ids must be positive; text and padding rows take zero")
    flat = torch.cat(ids).to(device=row_view.device, dtype=torch.float32)
    if int(row_view.max()) + 1 != len(flat):
        raise ValueError("Provide one view id for every packed view")
    return torch.where(row_view >= 0, flat[row_view.clamp(min=0)], torch.zeros((), device=row_view.device))
