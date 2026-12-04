"""FrameCrafter-style, image-only NVS on the MiniMax-H3 backbone.

Each image has one independent H3 VAE latent. The default NVS layout gives
every view temporal position zero. Opt-in Ref2VA uses frozen joint Qwen3-VL
image/text features and clean reference latents, with configurable visual
temporal positions. Both retain the camera projection and target-only flow loss.
Cameras enter as additive Plucker rays, as those rays plus SEVA-style
camera AdaLN in every block (``diffsynth.nvs.camera_adaln``), as camera PRoPE
inside attention (``diffsynth.nvs.prope``), or as one camera token per view
(``diffsynth.nvs.camera_tokens``). Existing MiniMaxH3Pipeline video/audio
inference is unaffected.
"""

import math
import os
import torch
from torch import nn

from ..diffusion import FlowMatchScheduler
from ..models.minimax_h3_dit import MiniMaxH3DiT, patchify_video, unpatchify_video
from ..nvs.camera_adaln import (camera_adaln_dim, camera_adaln_features, camera_adaln_noise_features,
                                camera_adaln_spec, disable_camera_adaln, enable_camera_adaln)
from ..nvs.camera_tokens import (camera_token_spec, draw_view_ids, enable_camera_tokens, frame_token_spec,
                                 insert_camera_rows, row_view_ids)
from ..nvs.cameras import (CAMERA_NORMALIZATIONS, DEPTH_FACTOR, DEPTH_NORMALIZATIONS, DEPTH_REDUCTIONS,
                           camera_token_features, frame_token_features, plucker_features)
from ..nvs.prope import PropeConfig, blend_from_identity, camera_prope_inputs, prope_view_matrices, ray_view_matrices
from ..nvs.camera_branch import (CAMERA_BRANCH_HEAD_DIM, CAMERA_BRANCH_HEADS, camera_branch_spec, disable_camera_branch,
                                 disable_prope_logit, enable_camera_branch, enable_prope_logit, prope_logit_spec)
from .minimax_h3_audio_video import (
    MiniMaxH3Pipeline, MiniMaxH3Unit_PackedSequenceBuilder, MiniMaxH3Unit_PromptEmbedder,
)


NVS_DOWNSAMPLE = 16
NVS_LATENT_CHANNELS = 24
NVS_CONDITION_DIM = (1 + NVS_LATENT_CHANNELS + 6 * NVS_DOWNSAMPLE ** 2) * 4
NVS_RAY_COLUMNS = slice((1 + NVS_LATENT_CHANNELS) * 4, NVS_CONDITION_DIM)   # rays of the condition
# How context views enter H3's main visual stream:
#   "noisy": context latents are noised at the target sigma and share its
#            timestep (FrameCrafter/Wan-I2V convention; the original recipe).
#   "clean": context latents stay clean in the main stream and their tokens
#            take H3's clean timestep, as in H3's own retake/reference paths.
# Both modes keep [mask, clean latent, rays] in the additive condition.
NVS_CONTEXT_MODES = ("noisy", "clean")
NVS_CONDITIONING_MODES = ("nvs", "ref2va")
NVS_REF2VA_POSITION_MODES = ("native", "zero_temporal")
# "rays": additive Plucker rays (original). "prope": camera PRoPE in attention.
# "token": one camera token per view, bound to it by a view axis in attention.
# "adaln": the additive rays, plus each token's rays offsetting every block's AdaLN (SEVA); with noise knots
#          the offsets also depend on each token's noise level (diffsynth.nvs.camera_adaln).
# "adaln-only": the camera AdaLN without the additive rays (the AdaLN reads the rays from the geometry).
# "prope-branch": no absolute camera input; every block gets a zero-initialized attention branch next to its
#          self-attention that sees the cameras only through PRoPE, i.e. relative transforms (diffsynth.nvs.camera_branch).
#          With ``PropeConfig(relative="ray")`` (10-06) the transforms are UCPE's per-token ray frames instead.
#          "prope" takes the ray frames too (10-06 U3): UCPE written into every head's channels past native RoPE
#          ([96:128], which H3 leaves without a position code), with no new weights.
# Outside "rays" and "adaln" the ray columns of the additive condition are zero.
# "prope-gated" (10-06): camera PRoPE in every head's attention channels [96:128] like "prope", blended in by a
#          zero-initialized per-head gate (starts as the pretrained model), with the depth units of the branch.
# "frame-token" (10-24): one absolute camera token per frame, bound to its frame by its exact native RoPE time; no
#          rays, PRoPE or camera branch (diffsynth.nvs.camera_tokens).
NVS_CAMERA_ENCODINGS = ("rays", "prope", "token", "adaln", "adaln-only", "prope-branch", "prope-gated", "frame-token")
NVS_TOKEN_ENCODINGS = ("token", "frame-token")   # camera rows in the packed layout
NVS_RAY_ENCODINGS = ("rays", "adaln")
NVS_ADALN_ENCODINGS = ("adaln", "adaln-only")
NVS_PROPE_ENCODINGS = ("prope", "prope-branch", "prope-gated")
NVS_RAY_PROPE_ENCODINGS = ("prope", "prope-branch")   # those that take PropeConfig(relative="ray")
# Condition dropout/guidance: adaln-only keeps the packed condition (rays zeroed), so its context content can be
# dropped; its camera lives in the AdaLN rows, which the condition-free passes keep (as SEVA's unconditional branch
# keeps its rays), so it has no camera dropout/guidance. In-attention "prope" (10-06, U3) likewise keeps its
# transforms in the condition-free passes: context dropout/guidance only.
NVS_GUIDANCE_ENCODINGS = (*NVS_RAY_ENCODINGS, "adaln-only", "prope", "prope-branch", "prope-gated")
# H3 modulates with t = 1 - sigma; its retake path assigns exactly 1.0 to
# preserved (clean) tokens.
NVS_CLEAN_TIMESTEP = 1.0


def sample_training_timestep(device, pure_noise_probability=0., training_shift=1., uniform_range=None):
    """Mix sigma=1 supervision with optionally shifted flow times.

    Pure-noise targets contain no target RGB layout. The remaining component
    samples a uniform ``u`` and maps it with the H3 flow shift
    ``sigma=s*u/(1+(s-1)*u)``.  A shift of one and probability zero preserve
    the original RNG path. ``uniform_range`` (lo, hi) (10-26, synchronized
    response-matching steps) draws ``u`` from that sub-interval instead, without
    pure-noise targets.
    """
    if not 0 <= pure_noise_probability <= 1:
        raise ValueError("pure_noise_probability must be finite and in [0, 1]")
    if not torch.isfinite(torch.as_tensor(training_shift)) or training_shift <= 0:
        raise ValueError("training_shift must be finite and positive")
    draw = torch.rand((), device=device)
    if uniform_range is not None:
        low, high = (float(v) for v in uniform_range)
        if pure_noise_probability or not 0 <= low < high <= 1:
            raise ValueError("uniform_range takes 0 <= lo < hi <= 1, without pure-noise targets")
        draw = low + draw * (high - low)
    if pure_noise_probability == 0:
        uniform = draw
        pure = torch.zeros_like(draw, dtype=torch.bool)
    elif pure_noise_probability == 1:
        return torch.full_like(draw, 1000.)
    else:
        pure = draw < pure_noise_probability
        uniform = (draw - pure_noise_probability) / (1 - pure_noise_probability)
    if training_shift == 1:
        return torch.where(pure, torch.full_like(draw, 1000.), uniform * 1000)
    sigma = training_shift * uniform / (1 + (training_shift - 1) * uniform)
    return torch.where(pure, torch.full_like(draw, 1000.), sigma * 1000)


def camera_config(nvs):
    """Adapter-metadata record of how cameras are encoded and normalized; ray-only, mean-radius adds nothing."""
    config = _camera_encoding_config(nvs)
    normalization = getattr(nvs, "camera_normalization", "mean-radius")
    # Mean-radius adapters omit the key, so their metadata is unchanged.
    if normalization == "mean-radius":
        return config
    config = dict(config, camera_normalization=normalization)
    if normalization in DEPTH_NORMALIZATIONS:
        config["camera_depth_factor"] = float(getattr(nvs, "camera_depth_factor", DEPTH_FACTOR))
        # The default (first context's near depth) adds nothing, so earlier depth adapters keep their metadata.
        if getattr(nvs, "camera_depth_reduce", "first") != "first":
            config["camera_depth_reduce"] = nvs.camera_depth_reduce
    return config


def _camera_encoding_config(nvs):
    encoding = getattr(nvs, "camera_encoding", "rays")
    adaln = camera_adaln_spec(getattr(nvs, "adaln_knots", 1), getattr(nvs, "adaln_gates", False),
                              getattr(nvs, "adaln_hidden", 0), getattr(nvs, "adaln_density", 1))
    if encoding == "frame-token":
        return dict(camera_encoding=encoding, camera_tokens=frame_token_spec())
    if encoding == "token":
        config = dict(camera_encoding=encoding, camera_tokens=camera_token_spec())
        if getattr(nvs, "token_adaln", False):
            config["camera_adaln"] = adaln
        return config
    if encoding in NVS_ADALN_ENCODINGS:
        return dict(camera_encoding=encoding, camera_adaln=adaln)
    if encoding == "prope-branch":
        head_dim = getattr(nvs, "branch_head_dim", CAMERA_BRANCH_HEAD_DIM)
        config = dict(camera_encoding=encoding, prope=nvs.prope.as_dict(),
                      camera_branch=camera_branch_spec(getattr(nvs, "branch_heads", CAMERA_BRANCH_HEADS), head_dim,
                                                       head_dim // 2, getattr(nvs, "branch_rank", 0),
                                                       getattr(nvs, "branch_order", 1),
                                                       getattr(nvs, "branch_frame_slots", 1),
                                                       getattr(nvs, "branch_key_phases", "slot"),
                                                       getattr(nvs, "branch_time_dims", 0)))
        if getattr(nvs, "token_adaln", False):   # 10-06: camera AdaLN of camera-frame rays (no pose, origin-free)
            config.update(camera_adaln=adaln, camera_adaln_frame="intrinsic")
        if getattr(nvs, "prope_logit_rank", 0):
            config["prope_logit"] = prope_logit_spec(nvs.prope_logit_rank)
        return config
    return {} if encoding == "rays" else dict(camera_encoding=encoding, prope=nvs.prope.as_dict())


def enable_nvs_conditioning(dit, *, device=None, dtype=None):
    """Add trainable input columns without replacing H3's pretrained projection.

    Adding this projection is equivalent to concatenating [noisy latent, mask,
    clean latent, rays] before a single linear projection. Zero initialization
    retains the pretrained visual embedding. Call before creating an optimizer
    or wrapping in DDP. The new projection stays resident when H3 is offloaded.
    """
    if not isinstance(dit, MiniMaxH3DiT) or dit.num_channels_latents != NVS_LATENT_CHANNELS:
        raise ValueError("NVS requires a MiniMax-H3 DiT with 24-channel image latents")
    if not hasattr(dit, "nvs_condition_proj"):
        parameter = next(dit.parameters())
        projection = nn.Linear(NVS_CONDITION_DIM, dit.hidden_size, bias=False,
                               device=device or parameter.device, dtype=dtype or parameter.dtype)
        nn.init.zeros_(projection.weight)
        dit.nvs_condition_proj = projection
    return dit


NVS_VIEW_TIMES = ("zero", "video", "keyframe", "keyframe2")


def build_nvs_packed(num_views, latent_h, latent_w, text_len, device, camera_tokens=False, view_time="zero"):
    """Use H3's spatial grid; every view at temporal position zero, or with ``view_time="video"`` on H3's native
    video time grid in packing order (contexts, then targets), as consecutive latent frames; ``"keyframe"`` puts view
    k on latent slot 5k, so every view sits on a single-frame slot of the grid (slots 5k+1..5k+4 hold 4 frames each);
    ``"keyframe2"`` uses slot 10k, every other single-frame slot (34 frames apart instead of 17)."""
    return build_nvs_packed_group([num_views], latent_h, latent_w, text_len, device, camera_tokens, view_time)


def build_nvs_ref2va_packed(num_views, num_context, latent_h, latent_w, text_tags, device,
                          position_mode="native"):
    """Native Ref2VA packing with an optional zero visual RoPE time axis.

    Text/Qwen token positions, spatial coordinates and modality tags are
    preserved. This position choice does not change diffusion timesteps.
    """
    if position_mode not in NVS_REF2VA_POSITION_MODES:
        raise ValueError(f"position_mode must be one of {NVS_REF2VA_POSITION_MODES}")
    if not 1 <= num_context < num_views or min(latent_h, latent_w) < 1 or latent_h % 2 or latent_w % 2:
        raise ValueError("Need context and target views on an even latent spatial grid")
    tags = torch.as_tensor(text_tags, dtype=torch.long, device="cpu")
    if tags.ndim != 1 or not len(tags) or not bool(((tags == 0) | (tags == 1)).all()):
        raise ValueError("Qwen reference tokens must carry text/vision modality tags")
    if not bool((tags == 0).any()) or not bool((tags == 1).any()):
        raise ValueError("Ref2VA requires jointly encoded image and text tokens")
    builder = MiniMaxH3Unit_PackedSequenceBuilder()
    refs = [dict(kind="image", latent_t=1, latent_h=latent_h, latent_w=latent_w)
            for _ in range(num_context)]
    packed = builder._build_packed_ref2va(len(tags), num_views - num_context,
                                         latent_h, latent_w, 0, refs)
    packed["token_tags"][packed["text_pos"]] = tags
    if position_mode == "zero_temporal":
        packed["img_position_ids"][0, packed["img_pos"], 0] = 0
    return builder._to_device(packed, device)


def build_nvs_packed_group(view_counts, latent_h, latent_w, text_len, device, camera_tokens=False, view_time="zero"):
    """Pack one or more scenes as independent attention segments in one sequence.

    Layout: ``[text_0 | views_0 | text_1 | views_1 | ... | pad]``. Every scene
    keeps the single-scene token order and position ids; ``cu_seqlens`` bounds
    each scene, so tokens never attend across scenes and identical position
    ids in different scenes are correct. ``scene_index`` maps every token to
    its scene for per-scene timestep modulation. A single scene reproduces
    ``build_nvs_packed`` exactly.

    With ``camera_tokens`` every view is preceded by its camera row
    (``insert_camera_rows``); ``camera_pos`` lists them and ``row_view`` maps
    rows to views, both in scene and view order.
    """
    view_counts = [int(count) for count in view_counts]
    text_lengths = list(text_len) if isinstance(text_len, (list, tuple)) else [text_len] * len(view_counts)
    if (not view_counts or len(text_lengths) != len(view_counts) or min(view_counts) < 1
            or any(type(length) is not int or length < 1 for length in text_lengths)
            or min(latent_h, latent_w) < 1
            or latent_h % 2 or latent_w % 2):
        raise ValueError("Need views, text tokens, and an even latent spatial grid")
    if view_time not in NVS_VIEW_TIMES:
        raise ValueError(f"view_time must be one of {NVS_VIEW_TIMES}")
    builder = MiniMaxH3Unit_PackedSequenceBuilder()
    parts = []
    for count, length in zip(view_counts, text_lengths):
        packed = builder._build_packed_fl2va(length, count, latent_h, latent_w, 0, [])
        if view_time == "zero":   # 10-17: "video" keeps the FL2VA video grid (views as consecutive latent frames)
            packed["img_position_ids"][0, packed["img_pos"], 0] = 0
        elif view_time in ("keyframe", "keyframe2"):   # 10-17: view k on the single-frame slot 5k (keyframe2: 10k)
            stride = 5 if view_time == "keyframe" else 10
            times = builder._video_t_grid(stride * count, float(length))[::stride]
            rows = (latent_h // 2) * (latent_w // 2)
            packed["img_position_ids"][0, packed["img_pos"], 0] = times.repeat_interleave(rows)
        if camera_tokens:
            packed = insert_camera_rows(packed, (latent_h // 2) * (latent_w // 2))
        parts.append(packed)
    used = [int(part["cu_seqlens"][1]) for part in parts]
    offsets = [0]
    for length in used:
        offsets.append(offsets[-1] + length)
    seq_len = builder._aligned_seq_len(offsets[-1])
    position_ids = torch.zeros(seq_len, 3, dtype=torch.float64)
    token_tags = torch.full((seq_len,), -1, dtype=torch.long)
    scene_index = torch.zeros(seq_len, dtype=torch.long)
    img_pos, text_pos, camera_pos = [], [], []
    row_view = torch.full((seq_len,), -1, dtype=torch.long)
    views_before = 0
    for index, (part, offset, length) in enumerate(zip(parts, offsets, used)):
        position_ids[offset:offset + length] = part["img_position_ids"][0, :length]
        token_tags[offset:offset + length] = part["token_tags"][:length]
        scene_index[offset:offset + length] = index
        img_pos.append(part["img_pos"] + offset)
        text_pos.append(part["text_pos"] + offset)
        if camera_tokens:
            camera_pos.append(part["camera_pos"] + offset)
            local = part["row_view"][:length]
            row_view[offset:offset + length] = torch.where(local >= 0, local + views_before, local)
            views_before += len(part["camera_pos"])
    packed = {
        "img_pos": torch.cat(img_pos), "audio_pos": torch.empty(0, dtype=torch.long), "text_pos": torch.cat(text_pos),
        "img_position_ids": position_ids[None], "token_tags": token_tags,
        "cu_seqlens": torch.tensor([*offsets, seq_len], dtype=torch.int32), "seq_len": seq_len,
        "scene_index": scene_index, "max_seqlen": max(used),
    }
    if camera_tokens:
        packed.update(camera_pos=torch.cat(camera_pos), row_view=row_view)
    return builder._to_device(packed, device)


def frame_normalization(normalization, num_context, near_depth, depth_factor):
    """``normalize_cameras`` keywords (frame tokens): the run's normalization; depth units without a near depth fall
    back as ``normalize_cameras`` does."""
    return dict(normalization=normalization, num_context=num_context,
                near_depth=near_depth if normalization in DEPTH_NORMALIZATIONS else None, depth_factor=depth_factor)


def image_register_matrices(c2w, intrinsics, height, width, reference_view, prope, *, grid, normalization,
                            num_context, near_depth, depth_factor):
    """``[views, G * G, 2, 4, 4]``: UCPE ray transforms of every view's G x G registers (10-27, registers on every
    frame: image NVS views are single-frame latents), in the frame and scale of the views' own ray transforms
    (``camera_geometry``), each through its cell's normalized centre (``ray_view_matrices`` ``grid``)."""
    prope = prope if isinstance(prope, PropeConfig) else PropeConfig.from_dict(prope)
    return ray_view_matrices(torch.as_tensor(c2w), torch.as_tensor(intrinsics), height, width,
                             token_size=2 * NVS_DOWNSAMPLE, grid=(grid, grid), reference_view=reference_view,
                             config=prope, normalization=normalization, num_context=num_context,
                             near_depth=near_depth, depth_factor=depth_factor)


def camera_geometry(c2w, intrinsics, height, width, reference_view, camera_encoding, prope,
                    normalization="mean-radius", num_context=None, near_depth=None, depth_factor=DEPTH_FACTOR,
                    slot_c2w=None, slot_intrinsics=None):
    """Plucker rays (zeroed outside ``NVS_RAY_ENCODINGS``) and per-view PRoPE matrices, or ``None``.

    Camera tokens come from ``camera_token_features``. ``normalization`` and ``num_context`` pick the
    ``normalize_cameras`` frame of the rays and of the PRoPE matrices (whose logits depend only on relative
    transforms, so only the scale matters). ``slot_c2w``/``slot_intrinsics`` (``[views, frame slots, ...]``, the frames
    of video latents) give the camera branch's ray transforms one camera per frame slot (``ray_view_matrices``).
    """
    if camera_encoding not in NVS_CAMERA_ENCODINGS:
        raise ValueError(f"camera_encoding must be one of {NVS_CAMERA_ENCODINGS}")
    if normalization != "mean-radius" and camera_encoding == "token":
        raise ValueError(f"{normalization} camera normalization does not support camera tokens")
    rays = plucker_features(c2w, intrinsics, height, width, reference_view=reference_view,
                            normalization=normalization, num_context=num_context, near_depth=near_depth,
                            depth_factor=depth_factor, zero=camera_encoding not in NVS_RAY_ENCODINGS)
    matrices = None
    if prope.relative == "ray" and camera_encoding not in NVS_RAY_PROPE_ENCODINGS:
        raise ValueError("Ray transforms (UCPE) are for the camera branch and in-attention PRoPE")
    if slot_c2w is not None and (camera_encoding != "prope-branch" or prope.relative != "ray"):
        raise ValueError("Frame-slot cameras are for the camera branch with ray transforms (UCPE)")
    if camera_encoding in NVS_PROPE_ENCODINGS:
        # Mean-radius ignores the depth arguments, so earlier in-attention PRoPE matrices are unchanged.
        frame = dict(normalization=normalization, num_context=num_context, near_depth=near_depth,
                     depth_factor=depth_factor)
        if prope.relative == "ray":   # one transform per DiT token: a 2x2 patch of the 16x latent
            matrices = ray_view_matrices(c2w, intrinsics, height, width, token_size=2 * NVS_DOWNSAMPLE,
                                         reference_view=reference_view, config=prope, slot_c2w=slot_c2w,
                                         slot_intrinsics=slot_intrinsics, **frame)
        else:
            matrices = prope_view_matrices(c2w, intrinsics, height, width, reference_view=reference_view,
                                           config=prope, **frame)
    return rays, matrices


def camera_adaln_rows(c2w, intrinsics, height, width, reference_view, density=1, normalization="mean-radius",
                      num_context=None, near_depth=None, depth_factor=DEPTH_FACTOR, intrinsic=False):
    """Camera AdaLN features of every visual token, for camera tokens (whose condition carries no rays).

    The same rays, token layout and features (``density`` rays per latent-cell side) the "adaln" encoding reads
    from its condition, in the ``normalization`` frame. ``intrinsic`` (10-06, the camera branch's option): every view
    in its own camera frame, i.e. only the pixels' viewing directions from the intrinsics, no pose and no origin.
    """
    if intrinsic:
        identity = torch.eye(4).expand(len(c2w), 4, 4).contiguous()
        rays = plucker_features(identity, intrinsics, height, width, normalize=False)
    else:
        rays = plucker_features(c2w, intrinsics, height, width, reference_view=reference_view,
                                normalization=normalization, num_context=num_context, near_depth=near_depth,
                                depth_factor=depth_factor)
    return camera_adaln_features(patchify_video(rays.permute(1, 0, 2, 3).unsqueeze(0)), NVS_DOWNSAMPLE, density)


def make_nvs_condition(context_latents, num_views, rays):
    """Pack [role mask, clean context latent, rays] for each 2x2 H3 patch.

    Context views come first. Target conditioning latents are zero: no target
    RGB information can enter this path, including during teacher supervision.
    """
    if context_latents.ndim != 5 or context_latents.shape[:2] != (1, NVS_LATENT_CHANNELS):
        raise ValueError("context_latents must have shape [1, 24, M, H/16, W/16]")
    count, h, w = context_latents.shape[2:]
    if not 1 <= count < num_views:
        raise ValueError("Need at least one context and one target view")
    if rays.shape != (num_views, 6 * NVS_DOWNSAMPLE ** 2, h, w):
        raise ValueError("Camera feature shape does not match the H3 image latents")
    known = context_latents.new_zeros(1, NVS_LATENT_CHANNELS, num_views, h, w)
    known[:, :, :count] = context_latents
    mask = context_latents.new_zeros(1, 1, num_views, h, w)
    mask[:, :, :count] = 1
    rays = rays.to(context_latents).permute(1, 0, 2, 3).unsqueeze(0)
    return patchify_video(torch.cat((mask, known, rays), dim=1))


# patchify_video keeps each latent channel's 2x2 patch together: columns [4c, 4c + 4) hold channel c of the
# [role mask, clean context latent, rays] stack that make_nvs_condition packs.
_CONDITION_CONTEXT = slice(4, 4 * (1 + NVS_LATENT_CHANNELS))
_CONDITION_RAYS = slice(4 * (1 + NVS_LATENT_CHANNELS), None)


def drop_nvs_condition(condition, *, camera=False, context=False):
    """A copy of a packed NVS condition without its rays (``camera``) or clean context latents (``context``).

    The role mask stays, so the model still knows which views are contexts. These are the condition-free
    inputs of condition dropout training and of the matching guidance passes at inference.
    """
    if not (camera or context):
        return condition
    if condition.shape[-1] != NVS_CONDITION_DIM:
        raise ValueError("Not a packed rays NVS condition")
    dropped = condition.clone()
    if camera:
        dropped[:, _CONDITION_RAYS] = 0
    if context:
        dropped[:, _CONDITION_CONTEXT] = 0
    return dropped


@torch.no_grad()
@torch.no_grad()
def encode_image_views(pipe, images, *, tiled=True, tile_size=256, tile_overlap=64, batched=True):
    """Independent process_image=True VAE encodes as ``[1, 24, views, h, w]``.

    Equal-size views go through the tiles together as one batch: the encoder keeps
    batch items independent, and one call per tile instead of per tile and view cut
    the 8-view 512 px encode from 0.45 s to 0.26 s on one GPU. Only BF16 kernel
    choices differ from ``batched=False`` (about 0.4% relative L2 on the latents).
    """
    pipe.load_models_to_device(["video_vae"])
    pixels = [pipe.preprocess_image(image.convert("RGB"), torch_dtype=torch.float32,
                                    min_value=0, max_value=1).unsqueeze(2) for image in images]
    groups = [pixels] if batched and len({tuple(p.shape) for p in pixels}) == 1 else [[p] for p in pixels]
    encoded = []
    for group in groups:
        latent = pipe.video_vae.encode_video(torch.cat(group), dtype=pipe.torch_dtype, process_image=True,
                                            tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
        if latent.ndim != 5 or latent.shape[:3] != (len(group), 24, 1):
            raise ValueError("H3 image VAE must produce exactly one 24-channel latent per view")
        encoded.extend(latent.to(device=pipe.device, dtype=pipe.torch_dtype).split(1))
    return torch.cat(encoded, dim=2)


def decode_image_latent(vae, latent, **vae_kwargs):
    """Decode one view using H3's pretrained temporal window, without other views.

    H3's image decoder still expands each latent into four frames. Repeating
    only this view over its five-token window preserves the decoder's normalized
    temporal RoPE; discard the three leading padding frames and take one image.
    """
    if latent.ndim != 5 or latent.shape[1:3] != (24, 1):
        raise ValueError("Decode one independent [B, 24, 1, H/16, W/16] image latent")
    window = latent.repeat(1, 1, vae.tokens_chunk_size, 1, 1)
    pixels = vae.decode_video(window, dtype=latent.dtype, process_image=True, **vae_kwargs)
    if pixels.ndim == 5:
        if pixels.shape[2] != vae.tokens_chunk_size * vae.vae_ratio_t:
            raise ValueError("Unexpected H3 image decoder temporal length")
        pixels = pixels[:, :, vae.frame_pre_padding]
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError("H3 image decoder must return one RGB image per view")
    return pixels


def lane_probe():
    """10-26 zero-training lane probes (diagnostics only, never in training or adapters): the JSON in
    LATENTNVS_LANE_PROBE, e.g. {"camera": 0} (every late lane on its latent's frame 0 camera), {"time": "latent"}
    (every lane at its latent's own time), {"rows": "none"} (no lane rows: the window's native-row cameras alone)."""
    import json
    import os
    text = os.environ.get("LATENTNVS_LANE_PROBE")
    probe = json.loads(text) if text else {}
    if set(probe) - {"camera", "time", "rows"} or probe.get("time", "frame") not in ("frame", "latent") \
            or probe.get("rows", "lanes") not in ("lanes", "none") or probe.get("camera") not in (None, 0, 1, 2, 3):
        raise ValueError(f"LATENTNVS_LANE_PROBE {text!r}: camera 0-3, time frame/latent, rows lanes/none")
    return probe


def model_fn_minimax_h3_nvs(dit, latents, timestep, prompt_embeds, packed, nvs_condition,
                           use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False,
                           num_context=None, prope_matrices=None, camera_tokens=None, view_ids=None,
                           camera_adaln=None, prope_strength=1.0, camera_branch_gate=None):
    """Predict noise-minus-clean flow using the native H3 DiT forward path.

    ``latents`` is one ``[1, 24, V, H/16, W/16]`` scene or a list of scenes
    packed by ``build_nvs_packed_group`` (one timestep per scene). Text can be
    one shared tensor or one variable-length tensor per scene. A list returns one
    prediction per scene.

    With ``num_context`` (one count, or one per scene) the first views of each
    scene are treated as H3 clean tokens: their rows take ``NVS_CLEAN_TIMESTEP``
    while target and text tokens keep the scene timestep, using H3's per-token
    modulation exactly as its retake path does. The caller must then place the
    clean context latents in ``latents``. ``None`` keeps one timestep per scene.

    ``prope_matrices`` (one ``[V, 2, 4, 4]`` tensor, or one per scene; per token
    ``[V, tokens per view, 2, 4, 4]`` for ray transforms) enables camera PRoPE on
    every visual row. ``prope_strength`` below 1 moves those transforms toward the identity
    (``blend_from_identity``; 10-17 UCPE warm-in); 0 is exactly the pretrained attention.

    ``camera_tokens`` (one ``[V, CAMERA_TOKEN_DIM]`` tensor, or one per scene)
    and ``view_ids`` (one ``[V]`` tensor of distinct view-axis ids per scene)
    fill the camera rows of a layout packed with ``camera_tokens=True``.

    A DiT with camera AdaLN layers reads its features from ``camera_adaln`` (one ``[V * H/32 * W/32,
    camera_adaln_dim]`` tensor, or one per scene; camera tokens, ``camera_adaln_rows``) or else from the
    condition's rays (the "adaln" encoding), at the DiT's ``camera_adaln_density``. Layers with noise knots also read each token's noise level: its
    scene's sigma, or zero for clean context tokens.

    ``camera_branch_gate`` (10-24, video camera dropout; a number or a one-element tensor in [0, 1]) multiplies every
    block's camera-branch output ("prope-branch" without a PRoPE logit adapter, which it would not cover): 0 is the
    model without camera information, computed with the branch kept in the autograd graph (``diffsynth.nvs.camera_branch``).
    It enters the branch inputs built here as a 0-dim tensor, so compiled blocks see a tensor, not a Python value. None
    (the default) adds nothing; ``camera_branch_off`` passes ignore it.
    """
    if camera_branch_gate is not None and (getattr(dit.blocks[0], "camera_branch", None) is None
                                           or hasattr(dit.blocks[0].attn, "prope_logit") or prope_matrices is None):
        raise ValueError("camera_branch_gate gates the camera branch of the prope-branch encoding (with its PRoPE "
                         "transforms, and without a PRoPE logit adapter, whose extra logits it would not remove)")
    single = torch.is_tensor(latents)
    scenes = [latents] if single else list(latents)
    if not scenes or any(scene.ndim != 5 or scene.shape[:2] != (1, NVS_LATENT_CHANNELS) for scene in scenes):
        raise ValueError("NVS processes scenes with [1, 24, V, H/16, W/16] latents")
    device = scenes[0].device
    rows = torch.cat([patchify_video(scene) for scene in scenes])
    img_pos, text_pos = packed["img_pos"], packed["text_pos"]
    seq_len, cu = packed["seq_len"], packed["cu_seqlens"]
    if len(rows) != len(img_pos):
        raise ValueError("Packed sequence and latent view counts do not match")
    query = late = None
    pool = getattr(dit, "frame_query_pool", 0)
    sigma_min = float(getattr(dit, "frame_query_sigma_min", 0.))
    if sigma_min and pool:   # 10-26 sigma-gated lanes: query rows only at noise levels sigma >= sigma_min
        pool = pool if float(torch.as_tensor(timestep).reshape(-1)[0]) / 1000. >= sigma_min else 0
    singles = tuple(packed.get("register_singles", ()))   # 10-27: single-frame views with registers too
    # 10-28: packed video clips (diffsynth.nvs.video.pack_video_scenes) get every clip's query rows in its own segment
    clips = not single and "scene_packings" in packed
    if pool and singles and not single and not clips:
        raise ValueError("Registers on single-frame views take one scene per forward")
    if clips and pool and "frame_query_matrices" in packed and (
            sigma_min or getattr(dit, "frame_query_native_checker", False) or getattr(dit, "frame_query_sparse", False)
            or getattr(dit, "frame_query_branch_only", False) or getattr(dit, "frame_query_attention_only", False)
            or getattr(dit, "frame_query_camera", False) or getattr(dit, "phase_readout", None) is not None
            or not (int(getattr(dit, "frame_query_start", 0)) or int(getattr(dit, "frame_query_grid", 0)))
            or (int(getattr(dit, "frame_query_start", 0)) and lane_probe())):
        raise ValueError("Packed clips take late query rows or registers in full blocks (no sigma gate, "
                         "checkerboard, sparse, branch- or attention-only lanes, camera tokens, phase readout, "
                         "block-0 lanes or lane probes): one clip per forward for those")
    if pool and (single or clips) and "frame_query_matrices" in packed and (packed.get("four_frame_latents")
                                                                            or singles):
        # 10-25 per-frame query rows (diffsynth.nvs.frame_query_tokens): appended, outputs dropped; with a start
        # block K > 0 (late expansion) they join at block K from their latents' hidden rows.
        from ..nvs.frame_query_tokens import ALL_FRAMES, extend_packed, frame_query_rows, select_frames
        frames = tuple(getattr(dit, "frame_query_frames", ALL_FRAMES))
        sparse = bool(getattr(dit, "frame_query_sparse", False))   # 10-26: one lane per latent, cells cycling frames
        start = int(getattr(dit, "frame_query_start", 0))
        tokens = (scenes[0].shape[3] // 2) * (scenes[0].shape[4] // 2)
        probe = lane_probe() if start else {}
        if probe.get("rows") == "none":   # 10-26 lane probe: the window (native rows on frame 0's camera), no lanes
            frames = ()
        checker = None
        if clips:
            from ..nvs.frame_query_tokens import extend_packed_group
            extended, query_pos = extend_packed_group(packed, tokens, scenes[0].shape[3], scenes[0].shape[4], pool,
                                                      frames, float(getattr(dit, "frame_query_time_offset", 0.)),
                                                      registers=int(getattr(dit, "frame_query_grid", 0)))
        elif getattr(dit, "frame_query_native_checker", False):   # 10-26 checkerboard: no lanes, native rows per frame
            from ..nvs.frame_query_tokens import checker_packed
            frames = ()
            extended, query_pos, checker = checker_packed(packed, tokens, scenes[0].shape[3], scenes[0].shape[4])
        else:
            extended, query_pos = extend_packed(packed, tokens, scenes[0].shape[3], scenes[0].shape[4], pool, frames,
                                                float(getattr(dit, "frame_query_time_offset", 0.)),
                                                lane_time=probe.get("time", "frame"), sparse=sparse and bool(frames),
                                                registers=int(getattr(dit, "frame_query_grid", 0)) if frames else 0,
                                                singles=singles if frames else ())
        if sparse and frames:
            if probe:
                raise ValueError("The lane probes take full lanes, not sparse ones")
            from ..nvs.frame_query_tokens import select_sparse, sparse_frames
            query_matrices = select_sparse(packed["frame_query_matrices"],
                                           sparse_frames(scenes[0].shape[3], scenes[0].shape[4], frames))
        else:
            query_matrices = select_frames(packed["frame_query_matrices"], frames)
        if probe.get("camera") is not None:   # 10-26 lane probe: every lane on one frame's camera of its latent
            query_matrices = packed["frame_query_matrices"].unflatten(0, (-1, 4))[:, [int(probe["camera"])] * len(frames)]
            query_matrices = query_matrices.flatten(0, 1)
        registers = int(getattr(dit, "frame_query_grid", 0))
        if start == 0 and not registers and not (getattr(dit, "frame_query_branch_only", False)
                                                 or getattr(dit, "frame_query_attention_only", False)):
            query = dict(pos=query_pos, matrices=query_matrices)
            query_rows = frame_query_rows(scenes[0], packed["four_frame_latents"], pool, frames)
            if getattr(dit, "frame_query_content", "latent") == "zero":   # 10-25: blank rows (camera tokens alone)
                query_rows = torch.zeros_like(query_rows)
            if getattr(dit, "frame_query_camera", False):   # 10-25: each row's frame camera token (one per cell)
                if "frame_query_cameras" not in packed:
                    raise ValueError("Frame query camera tokens need the packing's frame_query_cameras")
                cameras = packed["frame_query_cameras"]
                if tuple(frames) != ALL_FRAMES:
                    cameras = cameras.unflatten(0, (-1, 4))[:, list(frames)].flatten(0, 1)
                query["cameras"] = cameras.repeat_interleave(len(query_pos) // len(cameras), 0)
            rows = torch.cat((rows, query_rows))
            packed = extended
            seq_len, cu = packed["seq_len"], packed["cu_seqlens"]
        else:   # late lanes start from their latents' rows (pool > 1: each cell's mean, 10-25 night); 10-27
            # registers from block 0 too (their rows: the cell means of the embedded input rows)
            late = dict(packed=extended, pos=query_pos, matrices=query_matrices, start=start, tokens=tokens,
                        four=list(packed.get("four_frame_latents", ())), checker=checker,
                        views=len(packed["img_pos"]) // tokens)
    visual_pos = packed["img_pos"]   # the native rows (img_pos), then any query rows
    prompts = ([prompt_embeds] * len(scenes) if torch.is_tensor(prompt_embeds) else list(prompt_embeds))
    if (len(prompts) != len(scenes) or not prompts or any(
            not torch.is_tensor(prompt) or prompt.ndim != 2 or not len(prompt)
            or prompt.shape[1] != prompts[0].shape[1]
            for prompt in prompts)):
        raise ValueError("Provide one shared prompt tensor or one prompt per packed scene with equal text dimensions")
    text_lengths = [len(prompt) for prompt in prompts]
    if len(text_pos) != sum(text_lengths):
        raise ValueError("Packed text positions do not match the prompt length and scene count")
    x = rows.new_zeros(1, seq_len, rows.shape[-1])
    x[0].index_copy_(0, visual_pos, rows)
    refiner_cu = torch.tensor([0, *text_lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    timestep = torch.as_tensor(timestep, device=device, dtype=torch.float32).reshape(-1)
    if (timestep.numel() != len(scenes) or not torch.isfinite(timestep).all()
            or bool((timestep < 0).any()) or bool((timestep > 1000).any())):
        raise ValueError("timestep must be one finite scalar in [0, 1000] per scene")
    scene_index = packed.get("scene_index")
    if scene_index is None:
        scene_index = torch.zeros(seq_len, device=device, dtype=torch.long)
    scene_t = 1 - timestep / 1000
    if num_context is None:
        unique_timesteps, inverse_indices = scene_t, scene_index
    else:
        counts = list(num_context) if isinstance(num_context, (list, tuple)) else [num_context] * len(scenes)
        if len(counts) != len(scenes) or any(not 0 <= int(count) < scene.shape[2]
                                             for count, scene in zip(counts, scenes)):
            raise ValueError("num_context must give a valid context count for every scene")
        context_rows = torch.cat([
            torch.arange(scene.shape[2], device=device).repeat_interleave(
                (scene.shape[3] // 2) * (scene.shape[4] // 2)) < int(count)
            for scene, count in zip(scenes, counts)])
        token_t = scene_t[scene_index].clone()
        token_t[img_pos[context_rows]] = NVS_CLEAN_TIMESTEP
        unique_timesteps, inverse_indices = torch.unique(token_t, sorted=True, return_inverse=True)
    if late is not None:   # the extended sequence's timesteps, on one shared set of unique timesteps
        ext = late["packed"]
        row_t = unique_timesteps[inverse_indices]
        ext_t = row_t.new_full((ext["seq_len"],), float(scene_t[0]))
        used = late["packed"]["frame_query_used"]
        if "frame_query_native_index" in ext:   # 10-28 packed clips: the native rows sit in their clips' segments
            ext_t[ext["frame_query_native_index"]] = row_t[:used]
        else:
            ext_t[:used] = row_t[:used]
        source = ext["frame_query_sources"]
        if len(source):   # 10-27: a query row takes its latent's timestep (a context's register: the clean one)
            ext_t[late["pos"]] = row_t[source if source.ndim == 1 else source[:, 0]]
        joint, joint_inverse = torch.unique(torch.cat((row_t, ext_t)), sorted=True, return_inverse=True)
        unique_timesteps, inverse_indices = joint, joint_inverse[:len(row_t)]
        late["inverse_indices"] = joint_inverse[len(row_t):]
    camera_prope = None
    if prope_matrices is not None:
        matrices = [prope_matrices] if torch.is_tensor(prope_matrices) else list(prope_matrices)
        if len(matrices) != len(scenes) or any(m.shape[0] != scene.shape[2] for m, scene in zip(matrices, scenes)):
            raise ValueError("Provide PRoPE matrices for every view of every packed scene")
        if prope_strength != 1:
            matrices = [blend_from_identity(m, prope_strength) for m in matrices]
        camera_prope = camera_prope_inputs(
            matrices, [(scene.shape[3] // 2) * (scene.shape[4] // 2) for scene in scenes], img_pos)
        if query is not None:
            from ..nvs.frame_query_tokens import append_query_cameras
            query_matrices = query["matrices"]
            if prope_strength != 1:
                query_matrices = blend_from_identity(query_matrices, prope_strength)
            branch = getattr(dit.blocks[0], "camera_branch", None)
            camera_prope = append_query_cameras(camera_prope, query_matrices, query["pos"],
                                                getattr(branch, "frame_slots", 1))
        branch_layer = getattr(dit.blocks[0], "camera_branch", None)
        late_prope = None
        if late is not None:
            from ..nvs.frame_query_tokens import append_query_cameras
            late_matrices = late["matrices"]
            if prope_strength != 1:
                late_matrices = blend_from_identity(late_matrices, prope_strength)
            native_prope = camera_prope
            native_frame = getattr(dit, "frame_query_native_frame", None)
            if native_frame is not None:   # 10-25 night / 10-26: the native rows are one frame's (0: frame 0's)
                from ..nvs.frame_query_tokens import native_rows_frame0
                native_prope = native_rows_frame0(camera_prope, late["four"], late["tokens"], native_frame)
            if late.get("checker") is not None:   # 10-26 checkerboard: each native row its checker frame's camera
                from ..nvs.frame_query_tokens import native_rows_checker
                native_prope = native_rows_checker(camera_prope, late["four"], late["tokens"], late["checker"])
            native_index = late["packed"].get("frame_query_native_index")
            if native_index is not None:   # 10-28 packed clips: the native rows' positions in the extended sequence
                native_prope = dict(native_prope, index=native_index[native_prope["index"]])
            late_prope = append_query_cameras(native_prope, late_matrices, late["pos"],
                                              getattr(branch_layer, "frame_slots", 1))
        branch_pos, late_pos = visual_pos, late["packed"]["img_pos"] if late is not None else None
        native_branch = getattr(dit, "frame_query_native_branch", True)
        if late is not None and native_branch is not True:
            # 10-27: the 4-frame latents' native rows skip the camera branch in every block (False; registers carry
            # frames 0-3), or every native row does ("none": the cameras only through registers)
            from ..nvs.frame_query_tokens import drop_native_rows
            views = late["four"] if native_branch is False else range(late["views"])
            late_prope = drop_native_rows(late_prope, views, late["tokens"])
            late_pos = late_prope["index"]
            if late["start"]:
                camera_prope = drop_native_rows(camera_prope, views, late["tokens"])
                branch_pos = camera_prope["index"]
        if late is not None and "frame_query_native_index" in late["packed"]:
            # packed clips: each clip's native rows, then its query rows; the branch takes them in sequence order
            from ..nvs.frame_query_tokens import sort_camera_rows
            late_prope = sort_camera_rows(late_prope)
            late_pos = late_prope["index"]
        if branch_layer is not None and not getattr(dit, "camera_branch_off", False):
            # The camera branch's inputs read tensor values; build them outside the DiT so --compile-full can trace it.
            # Time channels (10-24) read a video packing's frame times; image packings have none.
            from ..nvs.camera_branch import camera_branch_inputs
            camera_prope = camera_branch_inputs(camera_prope, branch_pos, packed["img_position_ids"], cu,
                                                branch_layer.rope_dim, device, order=branch_layer.order,
                                                frame_slots=branch_layer.frame_slots,
                                                time_dims=branch_layer.time_dims,
                                                frame_times=packed.get("img_frame_times"))
            if late_prope is not None:
                if branch_layer.time_dims:
                    raise ValueError("Late frame queries have no frame times for the camera branch's time channels")
                late["camera_branch"] = camera_branch_inputs(
                    late_prope, late_pos, late["packed"]["img_position_ids"],
                    late["packed"]["cu_seqlens"], branch_layer.rope_dim, device, order=branch_layer.order,
                    frame_slots=branch_layer.frame_slots)
            if camera_branch_gate is not None:
                gate = (camera_branch_gate.to(device=device, dtype=torch.float32) if torch.is_tensor(camera_branch_gate)
                        else torch.full((), float(camera_branch_gate), device=device, dtype=torch.float32))
                if gate.numel() != 1:
                    raise ValueError("camera_branch_gate must be one number")
                camera_prope["gate"] = gate.reshape(())
                if late is not None and "camera_branch" in late:
                    late["camera_branch"]["gate"] = gate.reshape(())
    token_inputs = {}
    encoder = getattr(dit, "camera_token_mlp", None)
    if encoder is not None and encoder.frame_tokens and (camera_tokens is not None or "camera_pos" in packed):
        # Frame tokens (10-24): one feature row per camera row (every frame of every view), bound by time, no view ids.
        if camera_tokens is None or "camera_pos" not in packed or view_ids is not None:
            raise ValueError("Frame tokens need camera rows in the packed layout and their features, without view ids")
        features = [camera_tokens] if torch.is_tensor(camera_tokens) else list(camera_tokens)
        if len(features) != len(scenes) or any(feature.ndim != 2 for feature in features) or (
                sum(len(feature) for feature in features) != len(packed["camera_pos"])):
            raise ValueError("Provide one frame token feature row for every camera row of every packed scene")
        token_inputs = dict(camera_tokens=dict(index=packed["camera_pos"], features=torch.cat(features).to(device)))
    elif camera_tokens is not None or view_ids is not None or "camera_pos" in packed:
        if camera_tokens is None or view_ids is None or "camera_pos" not in packed:
            raise ValueError("Camera tokens need camera rows in the packed layout, their features and view ids")
        features = [camera_tokens] if torch.is_tensor(camera_tokens) else list(camera_tokens)
        ids = [view_ids] if torch.is_tensor(view_ids) else list(view_ids)
        if len(features) != len(scenes) or len(ids) != len(scenes) or any(
                feature.ndim != 2 or len(feature) != scene.shape[2] or len(scene_ids) != scene.shape[2]
                for feature, scene_ids, scene in zip(features, ids, scenes)):
            raise ValueError("Provide camera token features and view ids for every view of every packed scene")
        token_inputs = dict(camera_tokens=dict(index=packed["camera_pos"], features=torch.cat(features).to(device)),
                            view_ids=row_view_ids(packed["row_view"], ids))
    if query is not None and "cameras" in query:   # 10-25 per-frame camera tokens on the query rows
        if "camera_tokens" in token_inputs:
            raise ValueError("Frame query camera tokens and the camera-token encodings both use camera_token_mlp")
        token_inputs["camera_tokens"] = dict(index=query["pos"], features=query["cameras"].to(device))
    adaln_layer = getattr(dit.blocks[0], "camera_adaln", None)
    if camera_adaln is not None:
        token_inputs["camera_adaln"] = (camera_adaln if torch.is_tensor(camera_adaln)
                                        else torch.cat(list(camera_adaln))).to(device)
    elif adaln_layer is not None:
        token_inputs["camera_adaln"] = camera_adaln_features(nvs_condition[:, NVS_RAY_COLUMNS], NVS_DOWNSAMPLE,
                                                             getattr(dit, "camera_adaln_density", 1))
    adaln_dim = camera_adaln_dim(getattr(dit, "camera_adaln_density", 1))
    if adaln_layer is not None and "camera_adaln" in token_inputs and adaln_layer.in_features != adaln_dim:
        # Noise knots: weight each visual row's features by the hats of its own sigma (1 - its H3 timestep).
        row_t = unique_timesteps[inverse_indices.to(device)[img_pos.to(device)]]
        token_inputs["camera_adaln"] = camera_adaln_noise_features(
            token_inputs["camera_adaln"], 1 - row_t, adaln_layer.in_features // adaln_dim)
    if late is not None:
        ext = late["packed"]
        token_inputs["late_queries"] = dict(
            start=late["start"], end=int(getattr(dit, "frame_query_end", 0)), source=ext["frame_query_sources"],
            query=late["pos"], used=ext["frame_query_used"],
            frame_index=ext["frame_query_index"], branch_only=bool(getattr(dit, "frame_query_branch_only", False)),
            attention_only=bool(getattr(dit, "frame_query_attention_only", False)),
            img_position_ids=ext["img_position_ids"], token_tags=ext["token_tags"],
            inverse_indices=late["inverse_indices"], cu_seqlens=ext["cu_seqlens"], max_seqlen=ext["max_seqlen"],
            seq_len=ext["seq_len"], camera_branch=late.get("camera_branch"),
            native_index=ext.get("frame_query_native_index"))
    if (getattr(dit, "phase_readout", None) is not None and single and "four_frame_latents" in packed
            and camera_prope is not None and camera_prope.get("prepared")):
        # 10-25 phase readout (diffsynth.nvs.phase_readout): a native video scene's 4-frame target latents.
        token_inputs["phase_readout_layout"] = dict(
            latents=packed["four_frame_latents"], rows=(scenes[0].shape[3] // 2) * (scenes[0].shape[4] // 2),
            latent_h=scenes[0].shape[3], latent_w=scenes[0].shape[4],
            frames=list(getattr(dit, "frame_query_frames", (0, 1, 2, 3))))
    output_pos = img_pos
    if late is not None and "frame_query_native_index" in late["packed"] and not getattr(dit, "frame_query_end", 0):
        # 10-28 packed clips: the last block's sequence is the extended one, where every clip's rows moved
        output_pos = late["packed"]["frame_query_native_index"][img_pos]
    video, _ = dit(
        x=x, audio_x=rows.new_zeros(1, seq_len, 32),
        img_position_ids=packed["img_position_ids"], unique_timesteps=unique_timesteps,
        inverse_indices=inverse_indices,
        update_mask=None, token_tags=packed["token_tags"],
        prompt_embeds=torch.cat(prompts) if len(prompts) > 1 else prompts[0],
        img_pos_info={"position_ids": visual_pos}, audio_pos_info={"position_ids": packed["audio_pos"]},
        text_pos_info={"position_ids": text_pos}, img_pos_for_infer_output_info={"position_ids": output_pos},
        packed_seq_params={"cu_seqlens_q": cu, "max_seqlen_q": int(packed.get("max_seqlen", cu[1]))},
        refiner_packed_seq_params={"cu_seqlens_q": refiner_cu, "max_seqlen_q": max(text_lengths)},
        # Without the input projection (UCPE-style clean contexts, 10-06) the condition has no other reader in the DiT.
        skip_mask_out_condition=True, nvs_condition=nvs_condition if hasattr(dit, "nvs_condition_proj") else None,
        camera_prope=camera_prope,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload, **token_inputs,
    )
    # Native H3 predicts clean-minus-noise; the scheduler expects the opposite.
    predictions, start = [], 0
    for scene in scenes:
        count = scene.shape[2] * (scene.shape[3] // 2) * (scene.shape[4] // 2)
        predictions.append(-unpatchify_video(video[start:start + count], *scene.shape[2:]))
        start += count
    return predictions[0] if single else predictions


class MiniMaxH3NVSPipeline(nn.Module):
    """Wrap a loaded H3 pipeline for sparse posed-image training and inference.

    Use a trained NVS adapter for meaningful camera-controlled synthesis.
    FrameCrafter's released Wan weights are not compatible with this backbone.
    Images and pixel intrinsics must already match the requested resolution.
    """

    def __init__(self, pipe, context_mode="noisy", conditioning_mode="nvs",
                 ref2va_position_mode="zero_temporal", camera_encoding="rays", prope=None, require_vae=True):
        super().__init__()
        # Only training with latents encoded elsewhere may omit the VAE.
        if pipe.dit is None or (require_vae and pipe.video_vae is None):
            raise ValueError("Load an H3 DiT and video VAE before constructing the NVS pipeline")
        if context_mode not in NVS_CONTEXT_MODES:
            raise ValueError(f"context_mode must be one of {NVS_CONTEXT_MODES}")
        if conditioning_mode not in NVS_CONDITIONING_MODES:
            raise ValueError(f"conditioning_mode must be one of {NVS_CONDITIONING_MODES}")
        self.pipe = pipe
        self.context_mode = context_mode
        self.conditioning_mode = conditioning_mode
        self.set_ref2va_position_mode(ref2va_position_mode)
        self.camera_normalization, self.camera_depth_factor, self.camera_depth_reduce = "mean-radius", DEPTH_FACTOR, "first"
        self.view_time = "zero"
        self.prope_strength = 1.0   # 10-17: training-only UCPE warm-in (run.py --prope-warmup-steps); inference uses 1
        self.set_camera_encoding(camera_encoding, prope)
        self.reference_encoder = None
        enable_nvs_conditioning(pipe.dit, device=pipe.device, dtype=pipe.torch_dtype)

    @property
    def condition_projection(self):
        return hasattr(self.pipe.dit, "nvs_condition_proj")

    def set_condition_projection(self, enabled):
        """Keep (default) or remove the zero-initialized input projection of [role mask, clean context latent, rays].

        Without it (10-06, UCPE-style: the backbone's own reference conditioning plus a camera adapter) context
        views reach the model only as H3 clean tokens, so this needs ``clean`` contexts and a camera encoding that
        does not read rays from the projection. Call before ``configure_training``; saved adapters retain it.
        """
        if enabled:
            enable_nvs_conditioning(self.pipe.dit, device=self.pipe.device, dtype=self.pipe.torch_dtype)
            return
        if self.context_mode != "clean" or self.conditioning_mode != "nvs" or self.camera_encoding == "rays":
            raise ValueError("Removing the condition projection needs clean contexts, image-NVS conditioning and "
                             "a camera encoding other than additive rays")
        if hasattr(self, "nvs_adapter_config"):
            raise ValueError("Set the condition projection before configuring training")
        if hasattr(self.pipe.dit, "nvs_condition_proj"):
            del self.pipe.dit.nvs_condition_proj

    @classmethod
    def from_pretrained(cls, context_mode="noisy", conditioning_mode="nvs",
                        ref2va_position_mode="zero_temporal", camera_encoding="rays", prope=None,
                        require_vae=True, **kwargs):
        return cls(MiniMaxH3Pipeline.from_pretrained(**kwargs), context_mode=context_mode,
                   conditioning_mode=conditioning_mode, ref2va_position_mode=ref2va_position_mode,
                   camera_encoding=camera_encoding, prope=prope, require_vae=require_vae)

    def set_camera_encoding(self, camera_encoding, prope=None, adaln_knots=1, adaln_gates=False, adaln_hidden=0,
                            adaln_density=1, branch_heads=None, prope_logit_rank=None, branch_head_dim=None,
                            branch_rank=None, branch_order=None, branch_frame_slots=None, branch_key_phases=None,
                            branch_time_dims=None):
        """Choose rays, rays with camera AdaLN, camera PRoPE or camera tokens; saved adapters retain this choice.

        Camera tokens attach ``camera_token_mlp`` to the DiT and camera AdaLN a ``camera_adaln`` layer to each
        block; other encodings remove them. ``adaln_knots`` > 1 makes the camera AdaLN (the "adaln" encoding, or
        camera tokens with ``set_camera_adaln``) depend on the noise level, ``adaln_gates`` lets it offset the
        residual gates too, ``adaln_hidden`` > 0 makes its map nonlinear, and ``adaln_density`` > 1 gives it
        that many rays per latent-cell side (``diffsynth.nvs.camera_adaln``). ``branch_frame_slots`` (10-23) splits
        the camera branch's heads into frame slots (``diffsynth.nvs.camera_branch``); image views use one camera in
        every slot, so only video latents of four frames see the difference. ``branch_key_phases`` "all" (10-24) gives
        every head the keys of all frame slots (cross-phase keys), "slot" (the default) its own slot's.
        ``branch_time_dims`` T > 0 (10-24) gives every branch head T query/key channels under a RoPE of frame-exact
        video times; image NVS runs without them (``diffsynth.nvs.camera_branch``).
        """
        if camera_encoding not in NVS_CAMERA_ENCODINGS:
            raise ValueError(f"camera_encoding must be one of {NVS_CAMERA_ENCODINGS}")
        if ((adaln_knots != 1 or adaln_gates or adaln_hidden or adaln_density != 1)
                and camera_encoding not in (*NVS_ADALN_ENCODINGS, "token")):
            raise ValueError("Camera AdaLN noise knots, gates, hidden units and ray density need an AdaLN encoding "
                             "or camera tokens")
        if camera_encoding == "adaln-only" and self.conditioning_mode != "nvs":
            raise ValueError("The adaln-only encoding supports cached-text NVS conditioning, not Ref2VA")
        camera_adaln_spec(adaln_knots, hidden=adaln_hidden, density=adaln_density)   # validates the numbers
        if NVS_DOWNSAMPLE % adaln_density:
            raise ValueError(f"Camera AdaLN ray density must divide the {NVS_DOWNSAMPLE} px latent cell")
        self.adaln_gates, self.adaln_hidden, self.adaln_density = bool(adaln_gates), adaln_hidden, adaln_density
        if camera_encoding in NVS_TOKEN_ENCODINGS and self.conditioning_mode != "nvs":
            raise ValueError("Camera tokens support cached-text NVS conditioning, not Ref2VA")
        if camera_encoding in ("prope-branch", "prope-gated") and self.conditioning_mode != "nvs":
            raise ValueError("The camera branch supports cached-text NVS conditioning, not Ref2VA")
        prope = prope if isinstance(prope, PropeConfig) else PropeConfig.from_dict(prope)
        if prope.relative == "ray" and camera_encoding not in NVS_RAY_PROPE_ENCODINGS:
            raise ValueError("Ray transforms (UCPE) are for the camera branch and in-attention PRoPE")
        frame_slots = getattr(self, "branch_frame_slots", 1) if branch_frame_slots is None else branch_frame_slots
        if camera_encoding == "prope-branch" and frame_slots != 1 and prope.relative != "ray":
            raise ValueError("Camera branch frame slots need ray transforms (UCPE): one camera per frame")
        self.camera_encoding, self.prope, self.adaln_knots = camera_encoding, prope, adaln_knots
        self.token_adaln = False   # set_camera_adaln adds it back to camera tokens
        dit = self.pipe.dit
        if camera_encoding in NVS_TOKEN_ENCODINGS:
            frame = camera_encoding == "frame-token"
            existing = getattr(dit, "camera_token_mlp", None)
            created = existing is None or existing.frame_tokens != frame
            encoder = enable_camera_tokens(dit, device=self.pipe.device, dtype=self.pipe.torch_dtype, frame=frame)
            if created and hasattr(self, "nvs_adapter_config"):
                # Already configured for training: train the new encoder in float32 like the other new weights.
                encoder.float().requires_grad_(True)
        elif hasattr(dit, "camera_token_mlp"):
            del dit.camera_token_mlp
        if camera_encoding in NVS_ADALN_ENCODINGS:
            layers, created = enable_camera_adaln(dit, knots=adaln_knots, gates=self.adaln_gates,
                                                  hidden=self.adaln_hidden, density=adaln_density,
                                                  device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if created and hasattr(self, "nvs_adapter_config"):
                for layer in layers:
                    layer.float().requires_grad_(True)
        else:
            disable_camera_adaln(dit)
        if branch_heads is not None:   # the prope-branch head count (10-05: capacity); kept until changed
            self.branch_heads = branch_heads
        if branch_head_dim is not None:   # its channels per head, half RoPE (10-06: UCPE's width); kept until changed
            self.branch_head_dim = branch_head_dim
        if branch_rank is not None:   # 10-20: its shared low-rank bottleneck (0 = full rank); kept until changed
            self.branch_rank = branch_rank
        if branch_order is not None:   # 10-20: 2 = second-order (Kronecker-square) UCPE channels; kept until changed
            self.branch_order = branch_order
        if branch_frame_slots is not None:   # 10-23: heads per video frame of a latent; kept until changed
            self.branch_frame_slots = branch_frame_slots
        if branch_key_phases is not None:   # 10-24: "all" = cross-phase keys (every slot's); kept until changed
            self.branch_key_phases = branch_key_phases
        if branch_time_dims is not None:   # 10-24: time channels per head (0 = none); kept until changed
            self.branch_time_dims = branch_time_dims
        if prope_logit_rank is not None:   # 10-06: the PRoPE logit adapter's rank (0 = none); kept until changed
            self.prope_logit_rank = prope_logit_rank
        if camera_encoding == "prope-branch":
            head_dim = getattr(self, "branch_head_dim", CAMERA_BRANCH_HEAD_DIM)
            layers, created = enable_camera_branch(dit, heads=getattr(self, "branch_heads", CAMERA_BRANCH_HEADS),
                                                   head_dim=head_dim, rope_dim=head_dim // 2,
                                                   rank=getattr(self, "branch_rank", 0),
                                                   order=getattr(self, "branch_order", 1),
                                                   frame_slots=getattr(self, "branch_frame_slots", 1),
                                                   key_phases=getattr(self, "branch_key_phases", "slot"),
                                                   time_dims=getattr(self, "branch_time_dims", 0),
                                                   device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if created and hasattr(self, "nvs_adapter_config"):
                for layer in layers:
                    layer.float().requires_grad_(True)
        else:
            disable_camera_branch(dit)
        rank = getattr(self, "prope_logit_rank", 0) if camera_encoding == "prope-branch" else 0
        if rank:
            layers, created = enable_prope_logit(dit, rank, device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if created and hasattr(self, "nvs_adapter_config"):
                for layer in layers:
                    layer.float().requires_grad_(True)
        else:
            disable_prope_logit(dit)
        for block in dit.blocks:
            if camera_encoding == "prope-gated":
                if not hasattr(block.attn, "prope_gate"):
                    block.attn.prope_gate = torch.nn.Parameter(torch.zeros(block.attn.num_heads, device=self.pipe.device),
                                                               requires_grad=hasattr(self, "nvs_adapter_config"))
            elif hasattr(block.attn, "prope_gate"):
                del block.attn.prope_gate
        if hasattr(self, "nvs_adapter_config"):
            for key in ("camera_encoding", "prope", "camera_tokens", "camera_adaln", "camera_branch", "prope_logit",
                        "camera_adaln_frame", "camera_normalization", "camera_depth_factor", "camera_depth_reduce"):
                self.nvs_adapter_config.pop(key, None)
            self.nvs_adapter_config.update(camera_config(self))

    def set_camera_branch_key_phases(self, key_phases):
        """Cross-phase keys ("all") or each head's own slot ("slot") in the existing camera branch (10-24,
        ``diffsynth.nvs.camera_branch``). Unlike ``set_camera_encoding`` it creates, replaces and removes no layer, so a
        loaded or trained adapter keeps every weight; adapters record the choice."""
        dit = self.pipe.dit
        if getattr(self, "camera_encoding", "rays") != "prope-branch" or not hasattr(dit.blocks[0], "camera_branch"):
            raise ValueError("Key phases are a setting of the camera branch (prope-branch)")
        layer = dit.blocks[0].camera_branch
        camera_branch_spec(layer.heads, layer.head_dim, layer.rope_dim, layer.rank, layer.order, layer.frame_slots,
                           key_phases, layer.time_dims)   # validates
        if "tokens" in (key_phases, layer.key_phases) and key_phases != layer.key_phases:
            raise ValueError("Phase tokens (10-25) change the branch's output projection: set them with "
                             "set_camera_encoding, not as key phases of an existing branch")
        for block in dit.blocks:
            block.camera_branch.key_phases = key_phases
        self.branch_key_phases = key_phases
        if hasattr(self, "nvs_adapter_config"):
            self.nvs_adapter_config.update(camera_config(self))

    def set_view_time(self, view_time):
        """Temporal positions of the views (``build_nvs_packed``): "zero" (every view at time 0, all adapters before
        10-17) or "video" (H3's native video time grid in packing order). Adapters record a non-default choice."""
        if view_time not in NVS_VIEW_TIMES:
            raise ValueError(f"view_time must be one of {NVS_VIEW_TIMES}")
        self.view_time = view_time
        self._packed_group_cache = {}

    def set_camera_normalization(self, normalization, depth_factor=DEPTH_FACTOR, depth_reduce="first"):
        """Choose the camera frame (``normalize_cameras``): "mean-radius" (origin at the last view, scale the mean
        distance of all views) or "lager" (LagerNVS: origin at the first context, scale from the contexts only);
        saved adapters retain a non-default choice. Image NVS with any camera encoding but camera tokens; video NVS
        (10-07) "depth" only, without group rays. ``depth_reduce`` records which contexts' near depths the caller
        reduces to ``near_depth`` (the first's, or their geometric mean: ``diffsynth.nvs.cameras.reduce_near_depths``);
        depth normalizations only."""
        if normalization not in CAMERA_NORMALIZATIONS:
            raise ValueError(f"camera normalization must be one of {CAMERA_NORMALIZATIONS}")
        video = type(self) is not MiniMaxH3NVSPipeline
        if normalization != "mean-radius" and (self.camera_encoding == "token" or video and (
                normalization != "depth" or getattr(self, "group_rays", False))):
            raise ValueError(f"{normalization} camera normalization supports image NVS without camera tokens, and video "
                             "NVS by depth units without group rays")
        if not depth_factor > 0:
            raise ValueError("depth_factor must be positive")
        if depth_reduce not in DEPTH_REDUCTIONS or (depth_reduce != "first" and normalization not in DEPTH_NORMALIZATIONS):
            raise ValueError(f"depth_reduce must be one of {DEPTH_REDUCTIONS}, and not 'first' only with a depth "
                             "camera normalization")
        self.camera_normalization, self.camera_depth_factor = normalization, float(depth_factor)
        self.camera_depth_reduce = depth_reduce
        if hasattr(self, "nvs_adapter_config"):
            for key in ("camera_normalization", "camera_depth_factor", "camera_depth_reduce"):
                self.nvs_adapter_config.pop(key, None)
            self.nvs_adapter_config.update(camera_config(self))

    def set_camera_adaln(self, enabled):
        """Add SEVA-style camera AdaLN (``diffsynth.nvs.camera_adaln``) to camera tokens; saved adapters retain it.

        Every block's AdaLN then also reads each visual token's rays (``camera_adaln_rows``), while the
        condition still carries none. For rays use the "adaln" encoding. Changing the encoding clears it.
        """
        enabled = bool(enabled)
        if enabled and self.camera_encoding not in ("token", "prope-branch"):
            raise ValueError("Camera AdaLN as an option needs camera tokens or the camera branch; rays use 'adaln'")
        self.token_adaln = enabled
        dit = self.pipe.dit
        if enabled:
            layers, created = enable_camera_adaln(dit, knots=self.adaln_knots, gates=self.adaln_gates,
                                                  hidden=self.adaln_hidden, density=self.adaln_density,
                                                  device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if created and hasattr(self, "nvs_adapter_config"):
                for layer in layers:
                    layer.float().requires_grad_(True)
        elif self.camera_encoding not in NVS_ADALN_ENCODINGS:
            disable_camera_adaln(dit)
        if hasattr(self, "nvs_adapter_config"):
            self.nvs_adapter_config.pop("camera_adaln", None)
            self.nvs_adapter_config.update(camera_config(self))

    @property
    def adaln_rows(self):
        """Whether the camera AdaLN features come with the geometry (``camera_adaln_rows``) rather than from the
        condition's rays: camera tokens with the option, and the "adaln-only" encoding."""
        return self.token_adaln or self.camera_encoding == "adaln-only"

    def _camera_adaln(self, c2w, intrinsics, height, width, reference_view, num_context=None, near_depth=None):
        """Camera AdaLN features on the pipeline device when they come with the geometry, else None."""
        if not self.adaln_rows:
            return None
        return camera_adaln_rows(c2w, intrinsics, height, width, reference_view, self.adaln_density,
                                 self.camera_normalization, num_context, near_depth, self.camera_depth_factor,
                                 intrinsic=self.camera_encoding == "prope-branch").to(self.pipe.device)

    def _camera_geometry(self, c2w, intrinsics, height, width, reference_view, num_context=None, near_depth=None,
                         **slot_cameras):
        return camera_geometry(c2w, intrinsics, height, width, reference_view, self.camera_encoding, self.prope,
                               self.camera_normalization, num_context, near_depth, self.camera_depth_factor,
                               **slot_cameras)

    def _camera_tokens(self, c2w, intrinsics, height, width, reference_view, groups=None, view_c2w=None,
                       num_context=None, near_depth=None):
        """Camera-token inputs on the pipeline device, or None for the other encodings.

        Frame tokens take every camera of ``c2w`` (one per frame) normalized as the run normalizes ``view_c2w`` (its
        views' cameras; default ``c2w``), with ``num_context`` and ``near_depth``."""
        if self.camera_encoding == "frame-token":
            return frame_token_features(c2w if view_c2w is None else view_c2w, c2w, intrinsics, height, width,
                                        reference_view=reference_view, **self._normalization(num_context, near_depth)
                                        ).to(self.pipe.device)
        if self.camera_encoding != "token":
            return None
        return camera_token_features(c2w, intrinsics, height, width, reference_view=reference_view,
                                     groups=groups).to(self.pipe.device)

    def _normalization(self, num_context, near_depth):
        """``normalize_cameras`` keywords of this pipeline's camera frame."""
        return frame_normalization(self.camera_normalization, num_context, near_depth, self.camera_depth_factor)

    def set_ref2va_position_mode(self, mode):
        """Set a training ablation explicitly; saved adapters retain this choice."""
        if mode not in NVS_REF2VA_POSITION_MODES:
            raise ValueError(f"ref2va_position_mode must be one of {NVS_REF2VA_POSITION_MODES}")
        self.ref2va_position_mode = mode
        if hasattr(self, "nvs_adapter_config") and self.conditioning_mode == "ref2va":
            self.nvs_adapter_config["ref2va_position_mode"] = mode

    def _context_kwargs(self, num_context):
        """Per-token clean timesteps for context views in ``clean`` mode only."""
        return dict(num_context=num_context) if self.context_mode == "clean" else {}

    @staticmethod
    def _validate_images(images, height, width):
        if min(height, width) <= 0 or height % 32 or width % 32:
            raise ValueError("H3 NVS height and width must be positive multiples of 32")
        if not images or any(image.size != (width, height) for image in images):
            raise ValueError("All images must match height/width; resize images and intrinsics together")

    def encode_views(self, images, **vae_kwargs):
        """See ``encode_image_views``."""
        if self.pipe.video_vae is None:
            raise ValueError("This pipeline was loaded without a VAE; encode views where the VAE lives")
        return encode_image_views(self.pipe, images, **vae_kwargs)

    @torch.no_grad()
    def _prompt(self, prompt, text_embedding):
        if text_embedding is not None:
            if text_embedding.ndim != 2 or len(text_embedding) < 1 or not torch.isfinite(text_embedding).all():
                raise ValueError("text_embedding must be a finite nonempty [tokens, text_dim] tensor")
            return text_embedding.to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
        if self.pipe.text_encoder is None or self.pipe.tokenizer is None:
            raise ValueError("Provide a cached text_embedding or load the H3 text encoder and processor")
        # H3 tokenizes without special tokens; an empty string has zero tokens.
        return MiniMaxH3Unit_PromptEmbedder().process(self.pipe, prompt or " ")["prompt_embeds"]

    @torch.no_grad()
    def _reference_prompt(self, images, prompt, text_embedding, reference_features=None):
        """Encode exactly the ordered context RGB and caption, without persistent features."""
        if text_embedding is not None:
            raise ValueError("Ref2VA needs joint image+text encoding, not a text-only embedding")
        # Qwen always encodes clean context RGB. The context noise ablation
        # affects only the main-stream latents, not these reference features.
        if reference_features is None and self.reference_encoder is not None:
            reference_features = self.reference_encoder.encode(images, prompt or " ")
        if reference_features is not None:
            from ..nvs.online_reference import checked_features
            return checked_features(reference_features, images, prompt or " ",
                                    device=self.pipe.device, dtype=self.pipe.torch_dtype)
        if self.pipe.text_encoder is None or self.pipe.tokenizer is None:
            raise ValueError("Ref2VA requires the frozen H3 Qwen3-VL encoder and processor")
        self.pipe.text_encoder.eval()
        result = MiniMaxH3Unit_PromptEmbedder().process(
            self.pipe, prompt=prompt or " ",
            ref_blocks=[dict(kind="image", prepared_image=image.convert("RGB")) for image in images])
        return result["prompt_embeds"], result["text_token_tags"]

    def _prepare(self, images, c2w, intrinsics, height, width, reference_view, prompt,
                 text_embedding, reference_features=None, near_depth=None, **vae_kwargs):
        self._validate_images(images, height, width)
        count = len(c2w)
        if not 1 <= len(images) < count:
            raise ValueError("Cameras must describe M context views followed by at least one target")
        # Validate camera inputs before expensive VAE/text encoding.
        # Depth normalizations without a near depth fall back exactly as unlabelled training samples did.
        rays, prope_matrices = self._camera_geometry(c2w, intrinsics, height, width, reference_view, len(images),
                                                     near_depth)
        if self.camera_encoding == "frame-token" and self.view_time == "zero":
            raise ValueError("Frame tokens find their views by time: they need distinct view times (keyframe)")
        camera_tokens = self._camera_tokens(c2w, intrinsics, height, width, reference_view,
                                            num_context=len(images), near_depth=near_depth)
        camera_adaln = self._camera_adaln(c2w, intrinsics, height, width, reference_view, len(images), near_depth)
        context_latents = self.encode_views(images, **vae_kwargs)
        condition = make_nvs_condition(context_latents, count, rays)
        h, w = context_latents.shape[-2:]
        if self.conditioning_mode == "ref2va":
            prompt_embeds, tags = self._reference_prompt(images, prompt, text_embedding, reference_features)
            packed = build_nvs_ref2va_packed(count, len(images), h, w, tags, self.pipe.device,
                                             self.ref2va_position_mode)
        else:
            prompt_embeds = self._prompt(prompt, text_embedding)
            packed = build_nvs_packed(count, h, w, len(prompt_embeds), self.pipe.device, camera_tokens is not None,
                                      self.view_time)
        if getattr(self, "image_register_grid", 0):   # 10-27 registers on every frame
            packed = self._with_registers(packed, image_register_matrices(
                c2w, intrinsics, height, width, reference_view, self.prope, grid=self.image_register_grid,
                **self._normalization(len(images), near_depth)))
        inputs = dict(context_latents=context_latents, nvs_condition=condition, prompt_embeds=prompt_embeds,
                      packed=packed)
        if prope_matrices is not None:
            inputs["prope_matrices"] = prope_matrices.to(self.pipe.device)
        if camera_tokens is not None:
            inputs["camera_tokens"] = camera_tokens
        if camera_adaln is not None:
            inputs["camera_adaln"] = camera_adaln
        return inputs

    @staticmethod
    def prepare_training_geometry(sample, *, reference_view=-1, text_len=None, camera_encoding="rays", prope=None,
                                  camera_adaln=False, camera_normalization="mean-radius",
                                  camera_depth_factor=DEPTH_FACTOR, view_time="zero"):
        """Validate an NVSDataset sample and build its CPU-side camera features.

        This needs no GPU or model, so a trainer can run it on a background
        thread (see ``diffsynth.nvs.prefetch``) and pass the result to
        ``prepare_training_sample`` as ``geometry``. With ``text_len`` the H3
        packed layout is built here too. The cameras are kept so mismatched
        geometry is rejected rather than silently applied to another sample.
        Pass the pipeline's ``camera_encoding``, ``prope``, ``adaln_rows`` (as ``camera_adaln``) and
        ``camera_normalization`` configuration; ``camera_adaln`` may also be the camera AdaLN ray density (True is
        density 1). Depth normalizations read the first context's ``near_depth`` from the sample (None if absent).
        """
        images = sample["images"]
        count = int(sample["num_context"])
        if not 1 <= count < len(images):
            raise ValueError("num_context must leave at least one context and one target")
        expected = torch.arange(len(images)) < count
        for key, mask in (("context_mask", expected), ("target_mask", ~expected)):
            if key in sample and not torch.equal(torch.as_tensor(sample[key]).cpu(), mask):
                raise ValueError("NVS samples must put all context views before target views")
        if len(sample["c2w"]) != len(images):
            raise ValueError("Training images and cameras must have the same view count")
        width, height = images[0].size
        MiniMaxH3NVSPipeline._validate_images(images, height, width)
        c2w = torch.as_tensor(sample["c2w"]).detach().cpu().clone()
        intrinsics = torch.as_tensor(sample["K"]).detach().cpu().clone()
        prope = prope if isinstance(prope, PropeConfig) else PropeConfig.from_dict(prope)
        near_depth = sample.get("near_depth") if camera_normalization in DEPTH_NORMALIZATIONS else None
        near_depth = None if near_depth is None else float(near_depth)
        rays, prope_matrices = camera_geometry(c2w, intrinsics, height, width, reference_view, camera_encoding, prope,
                                               camera_normalization, count, near_depth, camera_depth_factor)
        geometry = dict(rays=rays, c2w=c2w, K=intrinsics, num_views=len(images), num_context=count,
                        height=height, width=width, reference_view=reference_view,
                        camera_encoding=camera_encoding, prope=prope.as_dict(), prope_matrices=prope_matrices,
                        camera_normalization=camera_normalization, near_depth=near_depth)
        if camera_encoding == "token":
            geometry["camera_tokens"] = camera_token_features(c2w, intrinsics, height, width,
                                                              reference_view=reference_view)
        if camera_encoding == "frame-token":
            if view_time == "zero":
                raise ValueError("Frame tokens find their views by time: they need distinct view times (keyframe)")
            geometry["camera_tokens"] = frame_token_features(
                c2w, c2w, intrinsics, height, width, reference_view=reference_view,
                **frame_normalization(camera_normalization, count, near_depth, camera_depth_factor))
        if camera_adaln:
            if camera_encoding not in ("token", "adaln-only", "prope-branch"):
                raise ValueError("Camera AdaLN rows come with the geometry only for camera tokens, adaln-only and "
                                 "the camera branch")
            geometry["camera_adaln"] = camera_adaln_rows(c2w, intrinsics, height, width, reference_view,
                                                         int(camera_adaln), camera_normalization, count,
                                                         near_depth, camera_depth_factor,
                                                         intrinsic=camera_encoding == "prope-branch")
        if text_len is not None:
            geometry["packed"] = build_nvs_packed(len(images), height // NVS_DOWNSAMPLE, width // NVS_DOWNSAMPLE,
                                                  text_len, "cpu", camera_encoding in NVS_TOKEN_ENCODINGS, view_time)
            geometry["view_time"] = view_time
            geometry["text_len"] = text_len
        return geometry

    @torch.no_grad()
    def prepare_training_sample(self, sample, *, prompt="", text_embedding=None,
                                reference_view=-1, geometry=None, reference_features=None,
                                clean_latents=None, **vae_kwargs):
        """Consume an NVSDataset sample, preserving context/target alignment.

        ``geometry`` may hold this sample's ``prepare_training_geometry`` result;
        otherwise it is computed here on the calling thread. ``clean_latents`` may hold
        the online service's ``encode_image_views`` result for exactly these ordered views.
        """
        images = sample["images"]
        if geometry is None:
            geometry = self.prepare_training_geometry(sample, reference_view=reference_view,
                                                      camera_encoding=self.camera_encoding, prope=self.prope,
                                                      camera_adaln=self.adaln_rows and self.adaln_density,
                                                      camera_normalization=self.camera_normalization,
                                                      camera_depth_factor=self.camera_depth_factor)
        elif (geometry["reference_view"] != reference_view or geometry["num_views"] != len(images)
              or geometry["num_context"] != int(sample["num_context"])
              or (geometry["width"], geometry["height"]) != images[0].size
              or not torch.equal(geometry["c2w"], torch.as_tensor(sample["c2w"]).detach().cpu())
              or not torch.equal(geometry["K"], torch.as_tensor(sample["K"]).detach().cpu())):
            raise ValueError("Precomputed geometry does not belong to this sample")
        if (geometry.get("camera_encoding", "rays") != self.camera_encoding
                or geometry.get("prope", PropeConfig().as_dict()) != self.prope.as_dict()
                or ("camera_adaln" in geometry) != self.adaln_rows
                or geometry.get("camera_normalization", "mean-radius") != self.camera_normalization
                or (self.camera_normalization in DEPTH_NORMALIZATIONS and geometry.get("near_depth") != (
                    None if sample.get("near_depth") is None else float(sample["near_depth"])))):
            raise ValueError("Precomputed geometry uses a different camera encoding")
        count = geometry["num_context"]
        grid = getattr(self, "image_register_grid", 0) or (
            getattr(self, "frame_query_grid", 0) if getattr(self, "frame_query_scope", "four") == "all" else 0)
        if grid and geometry.get("image_register_matrices") is None:   # 10-27 registers on every frame
            geometry = dict(geometry, image_register_matrices=image_register_matrices(
                geometry["c2w"], geometry["K"], geometry["height"], geometry["width"], reference_view, self.prope,
                grid=grid, **self._normalization(count, geometry.get("near_depth"))))
        if clean_latents is None:
            clean = self.encode_views(images, **vae_kwargs)
        else:
            from ..nvs.online_reference import views_identity
            if (clean_latents.get("views_identity") != views_identity(images) or vae_kwargs
                    or tuple(clean_latents["latents"].shape) != (1, 24, len(images), images[0].height // NVS_DOWNSAMPLE,
                                                                images[0].width // NVS_DOWNSAMPLE)):
                raise ValueError("Precomputed latents do not belong to these ordered views")
            clean = clean_latents["latents"].to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
        # Only the context slice reaches make_nvs_condition.
        condition = make_nvs_condition(clean[:, :, :count], len(images), geometry["rays"])
        if self.conditioning_mode == "ref2va":
            prompt_embeds, tags = self._reference_prompt(images[:count], prompt, text_embedding, reference_features)
            packed = build_nvs_ref2va_packed(len(images), count, *clean.shape[-2:], tags, self.pipe.device,
                                             self.ref2va_position_mode)
            return self._with_camera(dict(clean_latents=clean, num_context=count, nvs_condition=condition,
                                          prompt_embeds=prompt_embeds, packed=packed), geometry)
        prompt_embeds = self._prompt(prompt, text_embedding)
        packed = geometry.get("packed")
        if (packed is not None and geometry.get("text_len") == len(prompt_embeds)
                and geometry.get("view_time", "zero") == self.view_time):
            if tuple(clean.shape[-2:]) != (geometry["height"] // NVS_DOWNSAMPLE, geometry["width"] // NVS_DOWNSAMPLE):
                raise ValueError("H3 image latents do not match the precomputed packed layout")
            packed = MiniMaxH3Unit_PackedSequenceBuilder._to_device(packed, self.pipe.device)
        else:
            packed = build_nvs_packed(len(images), *clean.shape[-2:], len(prompt_embeds), self.pipe.device,
                                      self.camera_encoding in NVS_TOKEN_ENCODINGS, self.view_time)
        return self._with_camera(dict(clean_latents=clean, num_context=count, nvs_condition=condition,
                                      prompt_embeds=prompt_embeds, packed=packed), geometry)

    def _with_camera(self, prepared, geometry):
        """Add the geometry's PRoPE matrices or camera-token inputs, on the pipeline device. 10-27: the registers of
        every view (``image_register_matrices``) travel with the packing, as a video packing's frame query rows do."""
        for key in ("prope_matrices", "camera_tokens", "camera_adaln"):
            if geometry.get(key) is not None:
                prepared[key] = geometry[key].to(self.pipe.device)
        if geometry.get("image_register_matrices") is not None:
            prepared["packed"] = self._with_registers(prepared["packed"], geometry["image_register_matrices"])
        elif getattr(self.pipe.dit, "frame_query_register_all", False) and "four_frame_latents" not in prepared["packed"]:
            raise ValueError("Registers on every frame: prepare image NVS geometry with them (geometry_options)")
        return prepared

    def _with_registers(self, packed, matrices):
        """An image NVS packing with every view's registers (10-27): all views are single-frame latents."""
        if matrices.ndim != 5 or not len(matrices) or len(packed["img_pos"]) % len(matrices):
            raise ValueError("Register transforms must be [views, cells, 2, 4, 4] for every view")
        return dict(packed, frame_query_matrices=matrices.to(self.pipe.device),
                    register_singles=tuple(range(matrices.shape[0])))

    def set_image_registers(self, grid, start, native_branch):
        """Registers on every frame (10-27) in image NVS mode, as the joint adapter was trained: every view gets
        ``grid`` x ``grid`` registers from block ``start``; ``native_branch`` True keeps the native rows' rays on the
        camera branch, "none" takes them off (the cameras only through the registers)."""
        if self.camera_encoding != "prope-branch" or type(grid) is not int or not 1 <= grid <= 16 or start < 0 \
                or native_branch not in (True, False, "none"):
            raise ValueError("Image registers take the prope-branch encoding, a grid side in 1..16, a start block "
                             "and the native rows' branch setting")
        dit = self.pipe.dit
        self.image_register_grid = int(grid)
        dit.frame_query_pool, dit.frame_query_start, dit.frame_query_frames = 1, int(start), (0, 1, 2, 3)
        dit.frame_query_grid, dit.frame_query_native_branch = int(grid), native_branch
        dit.frame_query_register_all = True

    def _group_packed(self, view_counts, latent_h, latent_w, text_len):
        """Memoize multi-scene layouts; training groups repeat the same shape every step."""
        camera_tokens = self.camera_encoding in NVS_TOKEN_ENCODINGS
        key = (tuple(view_counts), latent_h, latent_w,
               tuple(text_len) if isinstance(text_len, (list, tuple)) else text_len, str(self.pipe.device),
               camera_tokens, self.view_time)
        cache = getattr(self, "_packed_group_cache", None)
        if cache is None:
            cache = self._packed_group_cache = {}
        if key not in cache:
            if len(cache) >= 16:
                cache.clear()
            cache[key] = build_nvs_packed_group(view_counts, latent_h, latent_w, text_len, self.pipe.device,
                                                camera_tokens, self.view_time)
        return cache[key]

    def _pack_scenes(self, scenes, view_counts, latent_h, latent_w):
        """The packing of several prepared scenes in one forward (image NVS: ``build_nvs_packed_group``)."""
        return self._group_packed(view_counts, latent_h, latent_w, [len(scene["prompt_embeds"]) for scene in scenes])

    def training_loss(self, prepared, *, timestep=None, noise=None,
                      use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False,
                      return_scene_losses=False, pure_noise_probability=0., training_shift=1., view_ids=None,
                      camera_dropout=0., context_dropout=0., camera_branch_gate=None, uniform_range=None):
        """Target-only flow matching, with uniformly sampled noise level by default.

        ``prepared`` is one ``prepare_training_sample`` result or a list of
        them. Scenes with matching resolutions are packed into DiT forwards as
        independent attention segments, each with its own noise level. Losses
        are averaged per scene across all shapes, matching a data-parallel group of the same
        scenes would produce. ``timestep`` and ``noise`` may be given per scene;
        a scalar timestep applies to every scene. Prepare frozen VAE/text
        features before wrapping the DiT in DDP.

        ``pure_noise_probability`` puts that fraction of sampled scenes at
        sigma=1; the remainder use uniform noise levels transformed by
        ``training_shift``. Explicit ``timestep`` values override sampling,
        including for fixed validation probes.

        Camera tokens draw random view-axis ids per scene unless ``view_ids``
        (one tensor per scene) is given. Explicit ``noise`` marks a fixed probe,
        whose ids are drawn from a fixed seed so the probe stays deterministic.

        Condition dropout (noisy contexts, or clean ones without the condition
        projection) trains the condition-free predictions that ``generate``
        guidance needs: ``camera_dropout`` of the scenes lose their rays, and
        independently ``context_dropout`` lose their context content (clean
        context latents zeroed, context views pure noise in the main stream).
        Zero keeps the RNG path unchanged.

        ``camera_branch_gate`` (10-24, run.py ``--video-camera-dropout``: the caller draws it, 0 or 1 per step and
        rank) multiplies every block's camera-branch output in this forward ("prope-branch"; see
        ``model_fn_minimax_h3_nvs``). It draws no random numbers; None leaves the forward unchanged.
        """
        if not 0 <= pure_noise_probability <= 1:
            raise ValueError("pure_noise_probability must be finite and in [0, 1]")
        if not (0 <= camera_dropout < 1 and 0 <= context_dropout < 1):
            raise ValueError("Condition dropout rates must be in [0, 1)")
        if (camera_dropout or context_dropout) and (
                self.camera_encoding not in NVS_GUIDANCE_ENCODINGS
                or (self.context_mode != "noisy" and self.condition_projection)
                or self.conditioning_mode != "nvs"):
            raise ValueError("Condition dropout supports rays/adaln-only/the camera branch with noisy contexts (or "
                             "clean ones without the condition projection) and cached-text NVS conditioning")
        if camera_dropout and self.camera_encoding not in NVS_RAY_ENCODINGS:
            raise ValueError("Camera dropout removes the condition's rays; adaln-only has none (use context dropout)")
        if camera_branch_gate is not None and (self.camera_encoding != "prope-branch" or torch.is_tensor(
                camera_branch_gate) or not 0 <= float(camera_branch_gate) <= 1):
            raise ValueError("camera_branch_gate takes a number in [0, 1], for the prope-branch encoding")
        if not torch.isfinite(torch.as_tensor(training_shift)) or training_shift <= 0:
            raise ValueError("training_shift must be finite and positive")
        scenes = [prepared] if isinstance(prepared, dict) else list(prepared)
        if not scenes:
            raise ValueError("training_loss needs at least one prepared scene")
        given_timestep = None if timestep is None else torch.as_tensor(timestep, dtype=torch.float32).reshape(-1)
        if given_timestep is not None and given_timestep.numel() not in (1, len(scenes)):
            raise ValueError("Provide one timestep for every scene, or a single shared timestep")
        given_noise = None if noise is None else ([noise] if torch.is_tensor(noise) else list(noise))
        if given_noise is not None and len(given_noise) != len(scenes):
            raise ValueError("Provide one noise tensor for every scene")
        if any((scene.get("prope_matrices") is None) != (self.camera_encoding not in NVS_PROPE_ENCODINGS)
               or (scene.get("camera_tokens") is None) != (self.camera_encoding not in NVS_TOKEN_ENCODINGS)
               or (scene.get("camera_adaln") is None) == self.adaln_rows for scene in scenes):
            raise ValueError("Prepared scenes do not match the pipeline camera encoding")
        if self.camera_encoding == "token" and view_ids is None:
            generator = None if given_noise is None else torch.Generator().manual_seed(0)
            view_ids = [draw_view_ids(scene["clean_latents"].shape[2], generator) for scene in scenes]
        if view_ids is not None and (self.camera_encoding != "token" or len(view_ids) != len(scenes)):
            raise ValueError("view_ids take one tensor per scene, for camera tokens only")
        timesteps, noises, latents, conditions = [], [], [], []
        for index, scene in enumerate(scenes):
            clean = scene["clean_latents"]
            if given_timestep is None:
                current = sample_training_timestep(
                    clean.device, pure_noise_probability, training_shift, uniform_range)
            else:
                current = given_timestep[index if given_timestep.numel() > 1 else 0]
            drop_camera = bool(camera_dropout) and torch.rand((), device=clean.device).item() < camera_dropout
            drop_context = bool(context_dropout) and torch.rand((), device=clean.device).item() < context_dropout
            conditions.append(drop_nvs_condition(scene["nvs_condition"], camera=drop_camera, context=drop_context))
            current = torch.as_tensor(current, device=clean.device, dtype=torch.float32)
            if not torch.isfinite(current).all() or not 0 <= current.item() <= 1000:
                raise ValueError("timestep must be one finite scalar in [0, 1000]")
            current_noise = torch.randn_like(clean) if given_noise is None else given_noise[index].to(clean)
            if current_noise.shape != clean.shape:
                raise ValueError("noise and clean_latents must have the same shape")
            sigma = current.to(clean.dtype) / 1000
            timesteps.append(current)
            noises.append(current_noise)
            noisy = (1 - sigma) * clean + sigma * current_noise
            if self.context_mode == "clean" and not (drop_context and not self.condition_projection):
                # H3 retake convention: preserved views enter the main stream clean.
                noisy[:, :, :scene["num_context"]] = clean[:, :, :scene["num_context"]]
            elif drop_context:
                # Context dropout: pure-noise context views (in clean mode without the projection, 10-06, they keep
                # the clean timestep, exactly as the context-guidance free pass at inference).
                noisy[:, :, :scene["num_context"]] = current_noise[:, :, :scene["num_context"]]
            latents.append(noisy)
        self.pipe.load_models_to_device(["dit"])
        groups = {}
        packing = getattr(self, "pack_scenes", frozenset())   # 10-28 video pipelines: "video" clips, joint "image" scenes
        for index, scene in enumerate(scenes):
            key = (*latents[index].shape[-2:], scene["prompt_embeds"].shape[1])
            kind = "video" if "img_frame_times" in scene["packed"] else "image"
            if self.conditioning_mode == "ref2va" or (getattr(self, "task", "nvs") != "nvs" and kind not in packing):
                # Preserve native per-scene reference or video positions; average separate forwards.
                key = (*key, index)
            elif getattr(self, "task", "nvs") != "nvs":   # packed clips keep their own positions in their segments
                key = (*key, kind)
            groups.setdefault(key, []).append(index)
        predicted = [None] * len(scenes)
        single_forwards = {}   # 10-26 lane distillation: a single scene's forward, to rerun without its lanes
        for indices in groups.values():
            first = indices[0]
            if len(indices) == 1:
                scene = scenes[first]

                def forward(first=first, scene=scene):
                    return model_fn_minimax_h3_nvs(
                        self.pipe.dit, latents[first], timesteps[first], scene["prompt_embeds"], scene["packed"],
                        conditions[first], use_gradient_checkpointing, use_gradient_checkpointing_offload,
                        prope_matrices=scene.get("prope_matrices"), camera_tokens=scene.get("camera_tokens"),
                        camera_adaln=scene.get("camera_adaln"),
                        view_ids=None if view_ids is None else view_ids[first], prope_strength=self.prope_strength,
                        camera_branch_gate=camera_branch_gate, **self._context_kwargs(scene["num_context"]))
                single_forwards[first] = forward
                predictions = [forward()]
            else:
                h, w = latents[first].shape[-2:]
                packed = self._pack_scenes([scenes[i] for i in indices], [latents[i].shape[2] for i in indices], h, w)
                condition = torch.cat([conditions[i] for i in indices])
                matrices = [scenes[i].get("prope_matrices") for i in indices]
                tokens = [scenes[i].get("camera_tokens") for i in indices]
                adaln = [scenes[i].get("camera_adaln") for i in indices]
                predictions = model_fn_minimax_h3_nvs(
                    self.pipe.dit, [latents[i] for i in indices], torch.stack([timesteps[i] for i in indices]),
                    [scenes[i]["prompt_embeds"] for i in indices], packed, condition,
                    use_gradient_checkpointing, use_gradient_checkpointing_offload,
                    prope_matrices=None if matrices[0] is None else matrices,
                    camera_tokens=None if tokens[0] is None else tokens,
                    camera_adaln=None if adaln[0] is None else adaln,
                    view_ids=None if view_ids is None else [view_ids[i] for i in indices],
                    prope_strength=self.prope_strength, camera_branch_gate=camera_branch_gate,
                    **self._context_kwargs([scenes[i]["num_context"] for i in indices]))
            for index, prediction in zip(indices, predictions):
                predicted[index] = prediction
        losses = []
        lane_distill = getattr(self, "lane_distill", None)
        dit = self.pipe.dit
        for index, (scene, prediction, current_noise, current_timestep) in enumerate(
                zip(scenes, predicted, noises, timesteps)):
            clean, count = scene["clean_latents"], scene["num_context"]
            losses.append((prediction[:, :, count:].float() - (current_noise - clean)[:, :, count:].float())
                          .square().mean())
            flow_loss = float(losses[-1].detach())
            if (lane_distill and getattr(dit, "frame_query_pool", 0) and scene["packed"].get("four_frame_latents")
                    and index not in single_forwards):
                raise ValueError("Lane distillation reruns one clip's forward: no packed clips")
            if (lane_distill and getattr(dit, "frame_query_pool", 0) and scene["packed"].get("four_frame_latents")
                    and index in single_forwards):
                # 10-26 lane distillation (the 10-25 Opus consult): the same weights without their lanes (the native
                # rows only, 0.43 of per-frame compute) learn the lane model's prediction (stop-gradient teacher) on
                # the same input, plus their own flow loss; the lane forward keeps its flow loss.
                pool = dit.frame_query_pool
                dit.frame_query_pool = 0
                try:
                    student = single_forwards[index]()
                finally:
                    dit.frame_query_pool = pool
                target = (current_noise - clean)[:, :, count:].float()
                student_flow = (student[:, :, count:].float() - target).square().mean()
                distill = (student[:, :, count:].float() - prediction[:, :, count:].detach().float()).square().mean()
                losses[-1] = losses[-1] + lane_distill["flow"] * student_flow + lane_distill["weight"] * distill
                self._last_lane_distill = dict(teacher_flow=flow_loss, student_flow=float(student_flow.detach()),
                                               distill=float(distill.detach()))
            # 10-24: the auxiliary losses' gradient at the model output relative to the flow loss's (user: compare
            # their effective strength, not their weights); measured when a statistic is printed.
            velocity_error = (prediction[:, :, count:].float() - (current_noise - clean)[:, :, count:].float()).detach()

            def output_gradient_ratio(auxiliary_loss):
                if not prediction.requires_grad:
                    return None
                grad = torch.autograd.grad(auxiliary_loss, prediction, retain_graph=True)[0][:, :, count:]
                flow_grad = 2 * velocity_error / velocity_error.numel()
                return round(float(grad.float().norm() / flow_grad.norm().clamp_min(1e-30)), 4)

            rank0 = os.environ.get("RANK", "0") == "0"
            every = int(os.environ.get("NVS_AUX_STATS_EVERY", "50"))   # statistics (and gradient ratios) interval
            if scene.get("video_pixel_loss_weight", 0.):   # 10-24 (diffsynth.nvs.video_pixel_loss)
                from ..nvs.video_pixel_loss import video_pixel_auxiliary
                arguments = (self.pipe.video_vae, clean, prediction, current_noise, current_timestep, count)
                auxiliary = video_pixel_auxiliary(*arguments, scene["video_pixel_loss_weight"],
                                                  window=scene["video_pixel_loss_window"],
                                                  blur=scene.get("video_pixel_loss_blur", 0.))
                if auxiliary is not None:
                    pixel_loss, stats = auxiliary
                    stats["flow_loss"] = flow_loss
                    applied = getattr(self, "_video_pixel_applied", 0) + 1
                    if applied <= 3 or applied % every == 0:
                        stats["grad_ratio"] = output_gradient_ratio(pixel_loss)
                        # NVS_PIXEL_PROBE_BLURS="0,3": the ratio of each blur at weight 1 on this sample (smoke tests)
                        for value in filter(None, os.environ.get("NVS_PIXEL_PROBE_BLURS", "").split(",")):
                            probe = video_pixel_auxiliary(*arguments, 1., window=scene["video_pixel_loss_window"],
                                                          blur=float(value))
                            stats[f"grad_ratio_w1_blur{value}"] = output_gradient_ratio(probe[0])
                            stats[f"loss_w1_blur{value}"] = round(float(probe[0].detach()), 5)
                    losses[-1] = losses[-1] + pixel_loss
                    self._video_pixel_applied = applied
                    self._last_video_pixel_stats = stats
                    if (applied <= 3 or applied % every == 0) and rank0:
                        print("VIDEO_PIXEL_LOSS", applied, stats, flush=True)
            if scene.get("video_phase_loss_weight", 0.):   # 10-24 (diffsynth.nvs.video_phase_loss)
                from ..nvs.video_phase_loss import video_phase_auxiliary
                auxiliary = video_phase_auxiliary(self.pipe.video_vae, clean, prediction, current_noise,
                                                  current_timestep, count, scene["video_phase_loss_weight"],
                                                  scene["video_phase_frames"], scene["video_phase_K"],
                                                  window=scene["video_phase_loss_window"])
                if auxiliary is not None:
                    phase_loss, stats = auxiliary
                    stats["flow_loss"] = flow_loss
                    applied = getattr(self, "_video_phase_applied", 0) + 1
                    if applied <= 3 or applied % every == 0:
                        stats["grad_ratio"] = output_gradient_ratio(phase_loss)
                    losses[-1] = losses[-1] + phase_loss
                    self._video_phase_applied = applied
                    self._last_video_phase_stats = stats
                    if (applied <= 3 or applied % every == 0) and rank0:
                        print("VIDEO_PHASE_LOSS", applied, stats, flush=True)
            if scene.get("frame_supervision_weight", 0.):   # 10-25 direct per-frame supervision (phase_readout)
                from ..nvs.phase_readout import frame_supervision_loss
                frame_loss = frame_supervision_loss(
                    self.pipe.dit.phase_readout, scene["frame_image_latents"], scene["frame_supervision_weight"],
                    mode=scene.get("frame_supervision_mode", "latent"),
                    active=float(current_timestep) / 1000. >= scene.get("frame_supervision_sigma_min", 0.))
                if frame_loss is not None:
                    losses[-1] = losses[-1] + frame_loss
                    applied = getattr(self, "_frame_loss_applied", 0) + 1
                    self._frame_loss_applied = applied
                    self._last_frame_loss_stats = dict(frame_loss=float(frame_loss.detach()), flow_loss=flow_loss,
                                                       sigma=float(current_timestep) / 1000.)
                    if (applied <= 3 or applied % every == 0) and rank0:
                        print("FRAME_LOSS", applied, self._last_frame_loss_stats, flush=True)
            pair = scene.get("video_response_pair")
            if pair is not None and scene.get("video_response_weight", 0.):   # 10-24 (diffsynth.nvs.video_response)
                low, high = scene["video_response_window"]
                if low <= float(current_timestep) / 1000. <= high:
                    from ..nvs.video_response import response_matching_loss
                    pair_clean = pair["clean_latents"]
                    if pair_clean.shape != clean.shape or pair["num_context"] != count:
                        raise ValueError("A response pair must keep its base's latent layout")
                    sigma_t = current_timestep.to(clean.dtype) / 1000
                    pair_noisy = (1 - sigma_t) * pair_clean + sigma_t * current_noise   # the base's noise
                    if self.context_mode == "clean":
                        pair_noisy[:, :, :count] = pair_clean[:, :, :count]
                    pair_prediction = model_fn_minimax_h3_nvs(
                        self.pipe.dit, pair_noisy, current_timestep, pair["prompt_embeds"], pair["packed"],
                        pair["nvs_condition"], use_gradient_checkpointing, use_gradient_checkpointing_offload,
                        prope_matrices=pair.get("prope_matrices"), camera_tokens=pair.get("camera_tokens"),
                        camera_adaln=pair.get("camera_adaln"), view_ids=None, prope_strength=self.prope_strength,
                        camera_branch_gate=camera_branch_gate, **self._context_kwargs(count))
                    if isinstance(pair_prediction, (list, tuple)):
                        pair_prediction = pair_prediction[0]
                    response_loss, stats = response_matching_loss(prediction, pair_prediction, clean, pair_clean,
                                                                   count, scene["video_response_weight"])
                    stats.update(sigma=float(current_timestep) / 1000., flow_loss=flow_loss)
                    applied = getattr(self, "_video_response_applied", 0) + 1
                    if (applied <= 3 or applied % every == 0) and pair_prediction.requires_grad:
                        grad = torch.autograd.grad(response_loss, pair_prediction, retain_graph=True)[0][:, :, count:]
                        flow_grad = 2 * velocity_error / velocity_error.numel()
                        stats["grad_ratio"] = round(float(grad.float().norm() / flow_grad.norm().clamp_min(1e-30)), 4)
                    losses[-1] = losses[-1] + response_loss
                    self._video_response_applied = applied
                    self._last_video_response_stats = stats
                    if (applied <= 3 or applied % every == 0) and rank0:
                        print("VIDEO_RESPONSE_LOSS", applied, stats, flush=True)
            jacobian = scene.get("video_jacobian_pair")
            if jacobian is not None and scene.get("video_jacobian_weight", 0.):   # 10-25 (video_response, sigma 1)
                from ..nvs.video_response import jacobian_matching_loss
                plus, minus = jacobian
                if any(side["clean_latents"].shape != clean.shape or side["num_context"] != count
                       for side in (plus, minus)):
                    raise ValueError("A Jacobian pair must keep its base's latent layout")
                full = torch.full_like(current_timestep, 1000.)

                def pure_noise_prediction(side, grad):
                    noisy = current_noise.clone()   # sigma = 1: the targets are the base's noise on both sides
                    if self.context_mode == "clean":
                        noisy[:, :, :count] = side["clean_latents"][:, :, :count]
                    with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
                        out = model_fn_minimax_h3_nvs(
                            self.pipe.dit, noisy, full, side["prompt_embeds"], side["packed"], side["nvs_condition"],
                            use_gradient_checkpointing, use_gradient_checkpointing_offload,
                            prope_matrices=side.get("prope_matrices"), camera_tokens=side.get("camera_tokens"),
                            camera_adaln=side.get("camera_adaln"), view_ids=None, prope_strength=self.prope_strength,
                            camera_branch_gate=camera_branch_gate, **self._context_kwargs(count))
                    return out[0] if isinstance(out, (list, tuple)) else out

                plus_prediction = pure_noise_prediction(plus, True)
                minus_prediction = pure_noise_prediction(minus, False)
                from ..nvs.video_response import JACOBIAN_FLOOR
                result = jacobian_matching_loss(plus_prediction, minus_prediction, plus["clean_latents"],
                                                minus["clean_latents"], count, scene["video_jacobian_weight"],
                                                floor=scene.get("video_jacobian_floor", JACOBIAN_FLOOR))
                if result is not None:
                    jacobian_loss, stats = result
                    stats.update(flow_loss=flow_loss, record=scene.get("video_jacobian_record"))
                    applied = getattr(self, "_video_jacobian_applied", 0) + 1
                    if (applied <= 3 or applied % every == 0) and plus_prediction.requires_grad:
                        grad = torch.autograd.grad(jacobian_loss, plus_prediction, retain_graph=True)[0][:, :, count:]
                        flow_grad = 2 * velocity_error / velocity_error.numel()
                        stats["grad_ratio"] = round(float(grad.float().norm() / flow_grad.norm().clamp_min(1e-30)), 4)
                    losses[-1] = losses[-1] + jacobian_loss
                    self._video_jacobian_applied = applied
                    self._last_video_jacobian_stats = stats
                    if (applied <= 3 or applied % every == 0) and rank0:
                        print("VIDEO_JACOBIAN_LOSS", applied, stats, flush=True)
        loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
        return (loss, losses) if return_scene_losses else loss

    @torch.no_grad()
    def generate(self, images, c2w, intrinsics, *, height=256, width=256,
                 prompt="", text_embedding=None, reference_view=-1, reference_features=None,
                 num_inference_steps=30, seed=42, cfg_scale=1.0,
                 negative_prompt="", negative_text_embedding=None,
                 tiled=True, tile_size=256, tile_overlap=64, noise=None,
                 camera_guidance=1.0, context_guidance=1.0, guidance_until=1.0, sampling_shift=None, near_depth=None,
                 stop_sigma=None):
        """Return M original context images followed by N generated target images.

        Optional ``noise`` binds random draws to physical views for permutation
        evaluations. It must cover all context/target views and overrides seed.
        The supplied tensor is never modified.

        ``camera_guidance`` and ``context_guidance`` w != 1 (adapters trained
        with condition dropout) each add a pass without rays or without context
        content, and the step uses ``cond + sum (w - 1) * (cond - free)``; one
        guidance alone is ``free + w * (cond - free)``. ``guidance_until``
        limits them to that leading fraction of the steps (the high-noise ones
        that fix the layout). ``sampling_shift`` replaces H3's flow schedule
        shift (2.22) of the inference steps.

        ``stop_sigma`` (10-25, the image stage of ``MiniMaxH3VideoNVSPipeline.generate_hybrid``) keeps only the
        steps with sigma > it; the last kept step then lands on sigma 0, so the targets are the decoded x0
        estimates at the switch.
        """
        if num_inference_steps < 1 or not torch.isfinite(torch.tensor(cfg_scale)) or cfg_scale < 1:
            raise ValueError("Need positive inference steps and finite cfg_scale >= 1")
        guidance = {key: float(w) for key, w in (("camera", camera_guidance), ("context", context_guidance))
                    if float(w) != 1}
        if any(not w >= 0 for w in guidance.values()) or not 0 <= guidance_until <= 1:
            raise ValueError("Guidance weights must be >= 0 and guidance_until in [0, 1]")
        if guidance and (self.camera_encoding not in NVS_GUIDANCE_ENCODINGS
                         or (self.context_mode != "noisy" and self.condition_projection)
                         or self.conditioning_mode != "nvs"):
            raise ValueError("Condition guidance supports noisy contexts (or clean ones without the condition "
                             "projection) and cached-text NVS conditioning")
        if "camera" in guidance and self.camera_encoding not in (*NVS_RAY_ENCODINGS, "prope-branch"):
            raise ValueError("Camera guidance drops the condition's rays; adaln-only has none (use context guidance)")
        if self.conditioning_mode == "ref2va" and cfg_scale != 1:
            raise ValueError("Ref2VA NVS currently supports cfg_scale=1 only")
        if getattr(self, "image_register_grid", 0) and cfg_scale != 1:
            raise ValueError("Image registers (10-27) support cfg_scale=1 only")
        noise_shape = (1, 24, len(c2w), height // 16, width // 16)
        if noise is not None and (noise.shape != noise_shape or not torch.isfinite(noise).all()):
            raise ValueError(f"noise must be finite with shape {noise_shape}")
        vae_kwargs = dict(tiled=tiled, tile_size=tile_size, tile_overlap=tile_overlap)
        inputs = self._prepare(images, c2w, intrinsics, height, width, reference_view,
                               prompt, text_embedding, reference_features=reference_features, near_depth=near_depth,
                               **vae_kwargs)
        context_latents = inputs.pop("context_latents")
        if self.camera_encoding == "token":
            inputs["view_ids"] = draw_view_ids(len(c2w), torch.Generator().manual_seed(seed))
        negative = None
        if cfg_scale != 1:
            negative_embeds = self._prompt(negative_prompt, negative_text_embedding)
            negative = dict(inputs, prompt_embeds=negative_embeds,
                            packed=build_nvs_packed(len(c2w), height // 16, width // 16,
                                                    len(negative_embeds), self.pipe.device,
                                                    self.camera_encoding in NVS_TOKEN_ENCODINGS, self.view_time))
        pipe = self.pipe
        scheduler = FlowMatchScheduler("MiniMax-H3")
        if sampling_shift is not None and not (math.isfinite(sampling_shift) and sampling_shift > 0):
            raise ValueError("sampling_shift must be finite and positive")
        scheduler.set_timesteps(num_inference_steps,
                                **({} if sampling_shift is None else {"shift": float(sampling_shift)}))
        if stop_sigma is not None:
            keep = scheduler.sigmas > float(stop_sigma) + 1e-6
            if not bool(keep.any()):
                raise ValueError("stop_sigma leaves no sampling step")
            scheduler.sigmas, scheduler.timesteps = scheduler.sigmas[keep], scheduler.timesteps[keep]
        latents = (pipe.generate_noise(noise_shape, seed=seed) if noise is None else
                   noise.to(device=pipe.device, dtype=pipe.torch_dtype).clone())
        context_noise = latents[:, :, :len(images)].clone()
        context_kwargs = self._context_kwargs(len(images))
        free = {key: dict(inputs, nvs_condition=drop_nvs_condition(inputs["nvs_condition"], **{key: True}))
                for key in guidance}
        guided_steps = int(round(guidance_until * len(scheduler.timesteps)))
        pipe.load_models_to_device(["dit"])
        for step, timestep in enumerate(scheduler.timesteps):
            # Training supplies the ground-truth context at this same state:
            # noised at sigma in "noisy" mode, clean in "clean" mode. Context
            # flow predictions have no supervision: never feed those
            # predictions back as context on the following sampling step.
            sigma = timestep.to(device=latents.device, dtype=latents.dtype) / 1000
            if self.context_mode == "clean":
                latents[:, :, :len(images)] = context_latents
            else:
                latents[:, :, :len(images)] = (1 - sigma) * context_latents + sigma * context_noise
            prediction = model_fn_minimax_h3_nvs(pipe.dit, latents, timestep, **inputs, **context_kwargs)
            if guidance and step < guided_steps:
                guided = prediction
                for key, weight in guidance.items():
                    free_latents = latents
                    if key == "context":   # as context dropout training: context views are pure noise
                        free_latents = latents.clone()
                        free_latents[:, :, :len(images)] = context_noise
                    # 10-06: the camera branch's free pass runs without the branches (prope-branch has no rays)
                    branch_off = key == "camera" and self.camera_encoding == "prope-branch"
                    pipe.dit.camera_branch_off = branch_off
                    try:
                        free_prediction = model_fn_minimax_h3_nvs(pipe.dit, free_latents, timestep, **free[key],
                                                                  **context_kwargs)
                    finally:
                        pipe.dit.camera_branch_off = False
                    guided = guided + (weight - 1) * (prediction - free_prediction)
                prediction = guided
            if negative is not None:
                unconditional = model_fn_minimax_h3_nvs(pipe.dit, latents, timestep, **negative, **context_kwargs)
                prediction = unconditional + cfg_scale * (prediction - unconditional)
            latents = scheduler.step(prediction, timestep, latents)
        pipe.load_models_to_device(["video_vae"])
        result = [image.copy() for image in images]
        for index in range(len(images), len(c2w)):
            pixels = decode_image_latent(pipe.video_vae, latents[:, :, index:index + 1], **vae_kwargs)
            result.append(pipe.vae_output_to_image(pixels, min_value=0, max_value=1))
        pipe.load_models_to_device([])
        return result
