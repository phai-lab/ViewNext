"""FrameCrafter-style geometry, adapted to the data engine's OpenCV c2w poses.

Reference: szqwu/FrameCrafter, camera_utils.py (Apache-2.0).
Ray channels are [direction, origin cross direction], sampled at pixel centers.
Intrinsics must already describe the resized/cropped images.
"""

import math

import torch
import torch.nn.functional as F


def _cameras(c2w):
    poses = torch.as_tensor(c2w, dtype=torch.float32)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not len(poses):
        raise ValueError("c2w must have shape [views, 4, 4] with at least one view")
    if not torch.isfinite(poses).all():
        raise ValueError("Camera poses must be finite")
    bottom = poses.new_tensor([0, 0, 0, 1]).expand(len(poses), -1)
    rotation = poses[:, :3, :3]
    identity = torch.eye(3, device=poses.device).expand(len(poses), -1, -1)
    if (not torch.allclose(poses[:, 3], bottom, atol=1e-5)
            or not torch.allclose(rotation.mT @ rotation, identity, atol=1e-3)
            or not torch.allclose(torch.linalg.det(rotation), poses.new_ones(len(poses)), atol=1e-3)):
        raise ValueError("c2w must contain rigid homogeneous transforms")
    return poses


FIRST_ORIGIN = ("lager", "mean-first", "lager-depth", "depth")   # origin = the first context camera
LAST_ORIGIN = ("lager-last", "lager-depth-last", "depth-last")    # their scales with mean-radius's origin (last view)
CAMERA_NORMALIZATIONS = ("mean-radius", *FIRST_ORIGIN, *LAST_ORIGIN)
DEPTH_NORMALIZATIONS = ("lager-depth", "depth", "lager-depth-last", "depth-last")   # need the first context's near depth
LAGER_SCALE = 1.35        # LagerNVS data/normalization.py CAMERA_SCALE_MULTIPLIER
LAGER_MAX_DISTANCE = 4.   # farthest normalized camera before the scale grows to keep it there
DEPTH_FACTOR = 2.         # depth unit: scale = DEPTH_FACTOR x near depth (10-05: puts k = 1 ranges near lager's)
# Which contexts' near depths make the unit: the first context's (it is the origin of the first-context frames), or
# the geometric mean over every context (10-05: an encoding without an origin, prope-branch, cannot tell which context
# is first, so a first-context unit is ambiguous to it by the contexts' depth ratio, 1.2x typical, up to ~2x).
DEPTH_REDUCTIONS = ("first", "geomean")


def reduce_near_depths(depths, rule="first"):
    """The near depth that sets the unit, from the contexts' near depths in context order (None = no label).

    "first": the first context's; "geomean": the geometric mean of the labelled contexts' (order-free). Returns None
    when the rule has no label to use."""
    if rule not in DEPTH_REDUCTIONS:
        raise ValueError(f"near-depth reduction must be one of {DEPTH_REDUCTIONS}")
    depths = list(depths)
    if rule == "first":
        return depths[0] if depths else None
    known = [float(d) for d in depths if d is not None]
    if any(not (math.isfinite(d) and d > 0) for d in known):
        raise ValueError("near depths must be finite and positive")
    return math.exp(sum(math.log(d) for d in known) / len(known)) if known else None


def normalize_cameras(c2w, reference_view=-1, *, normalization="mean-radius", num_context=None, near_depth=None,
                      depth_factor=DEPTH_FACTOR):
    """Put the reference camera at identity; divide translations by a scene scale.

    "mean-radius" (default): the scale is the mean distance of every context/target camera to the reference, as
    in FrameCrafter. The other frames put the first context camera at identity (``reference_view`` is ignored):
    - "mean-first": the mean distance of every camera to it, as mean-radius;
    - "lager" (LagerNVS, data/normalization.py): 1.35 x the farthest of the ``num_context`` context cameras from
      it, so targets do not move the frame. With one context there is no baseline, so the scale is the mean
      distance of all cameras; with near-duplicate contexts it grows until no camera is farther than
      ``LAGER_MAX_DISTANCE`` (LagerNVS resamples such training samples instead);
    - "lager-depth": lager, but one context uses ``depth_factor`` x ``near_depth`` (the context's median depth in
      pose units, diffsynth.nvs.near_depth) when it is given;
    - "depth": ``depth_factor`` x ``near_depth`` for any number of contexts (lager's rule when it is missing).
    "lager-last", "lager-depth-last" and "depth-last" (10-05) keep mean-radius's origin (the last view, a target) with
    those scales: the context baseline is still measured from the first context, the cap from the origin, and one
    context without a near depth uses the mean distance to the origin (mean-radius).
    Co-located cameras remain finite. Returns a new float32 pose tensor and the scene scale.
    Keep the reference camera fixed when permuting a multi-target view set.
    """
    poses = _cameras(c2w)
    if normalization not in CAMERA_NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {CAMERA_NORMALIZATIONS}")
    if normalization != "mean-radius":
        if normalization != "mean-first" and (num_context is None or not 1 <= num_context < len(poses)):
            raise ValueError(f"{normalization} normalization needs 1 <= num_context < views")
        reference_view = _origin_view(reference_view, normalization)
    if near_depth is not None and not (math.isfinite(float(near_depth)) and float(near_depth) > 0):
        raise ValueError("near_depth must be finite and positive")
    if not depth_factor > 0:
        raise ValueError("depth_factor must be positive")
    if not -len(poses) <= reference_view < len(poses):
        raise ValueError("reference_view is outside the camera array")
    reference = poses[reference_view]
    rotation = reference[:3, :3].T
    translations = (poses[:, :3, 3] - reference[:3, 3]) @ rotation.T
    distances = translations.norm(dim=-1)
    # context baseline from the first context (with a first-context origin these are the same distances)
    baseline = (poses[:, :3, 3] - poses[0, :3, 3]).norm(dim=-1) if normalization in LAST_ORIGIN else distances
    depth_unit = near_depth is not None and (normalization in ("depth", "depth-last") or
                                             normalization in ("lager-depth", "lager-depth-last") and num_context == 1)
    if depth_unit:
        scale = distances.new_tensor(float(depth_factor) * float(near_depth))
    elif normalization in ("mean-radius", "mean-first") or num_context == 1:
        scale = distances.mean().clamp_min(1e-12)
    else:
        scale = torch.maximum(LAGER_SCALE * baseline[:num_context].max(),
                              distances.max() / LAGER_MAX_DISTANCE).clamp_min(1e-12)
    normalized = poses.clone()
    normalized[:, :3, :3] = rotation @ poses[:, :3, :3]
    normalized[:, :3, 3] = translations / scale
    return normalized, scale


def _origin_view(reference_view, normalization):
    """The camera ``normalize_cameras`` puts at identity: ``reference_view`` for mean-radius, else its fixed origin."""
    if normalization == "mean-radius":
        return reference_view
    return 0 if normalization in FIRST_ORIGIN else -1


def normalize_cameras_like(c2w, others, reference_view=-1, **normalization):
    """``others`` (``[..., 4, 4]`` camera-to-world) in the frame and scale ``normalize_cameras`` gives ``c2w``.

    10-07, for frame slots: the other frames of a video latent's group join its representative camera's normalized
    frame without changing it (adding them to ``c2w`` would move a mean-radius scale). A camera equal to one of ``c2w``
    gets that camera's normalized pose up to float rounding.
    """
    poses = _cameras(c2w)
    _, scale = normalize_cameras(poses, reference_view, **normalization)
    others = torch.as_tensor(others, dtype=torch.float32)
    if others.ndim < 3 or others.shape[-2:] != (4, 4):
        raise ValueError("Other cameras must be [..., 4, 4] transforms")
    _cameras(others.reshape(-1, 4, 4))   # finite rigid transforms
    reference = poses[_origin_view(reference_view, normalization.get("normalization", "mean-radius"))]
    rotation = reference[:3, :3].T
    normalized = others.clone()
    normalized[..., :3, :3] = rotation @ others[..., :3, :3]
    normalized[..., :3, 3] = (others[..., :3, 3] - reference[:3, 3]) @ rotation.T / scale
    return normalized


def plucker_features(c2w, intrinsics, height, width, *, downsample_factor=16,
                     reference_view=-1, normalize=True, normalization="mean-radius", num_context=None,
                     near_depth=None, depth_factor=DEPTH_FACTOR, zero=False):
    """Return [V, 6*s*s, H/s, W/s] rays in PixelUnshuffle channel order.

    H3 uses s=16 (1536 channels); FrameCrafter's Wan implementation uses s=8.
    Geometry is computed in float32 even when the diffusion model uses bf16.
    Neither the poses nor the intrinsics are modified. ``normalization`` and
    ``num_context`` select the ``normalize_cameras`` frame.
    ``zero`` validates the same geometry but skips rays unused by camera-only encodings.
    """
    if (not isinstance(downsample_factor, int) or downsample_factor < 1
            or not isinstance(height, int) or not isinstance(width, int)
            or min(height, width) < 1
            or height % downsample_factor or width % downsample_factor):
        raise ValueError("Image dimensions must be positive multiples of downsample_factor")
    poses = _cameras(c2w)
    K = _intrinsics(intrinsics, len(poses), poses.device)
    if normalize:
        poses, _ = normalize_cameras(poses, reference_view, normalization=normalization, num_context=num_context,
                                     near_depth=near_depth, depth_factor=depth_factor)
    if zero:
        return poses.new_zeros(len(poses), 6 * downsample_factor ** 2,
                               height // downsample_factor, width // downsample_factor)
    y, x = torch.meshgrid(torch.arange(height, device=K.device),
                          torch.arange(width, device=K.device), indexing="ij")
    pixels = torch.stack((x + .5, y + .5, torch.ones_like(x)), dim=-1).float()
    rays = _rays(poses, K, pixels).permute(0, 3, 1, 2)
    return F.pixel_unshuffle(rays, downsample_factor)


def _intrinsics(intrinsics, count, device):
    K = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
    if K.shape != (count, 3, 3):
        raise ValueError("intrinsics must have shape [views, 3, 3], matching c2w")
    if (not torch.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any()
            or not torch.allclose(K[:, 2], K.new_tensor([0, 0, 1]).expand(len(K), -1))
            or (torch.linalg.det(K).abs() < 1e-12).any()):
        raise ValueError("Intrinsics must be finite, invertible pixel calibration matrices")
    return K


def _rays(poses, K, pixels):
    """``[V, h, w, 6]`` rays [direction, origin x direction] through homogeneous pixels ``[h, w, 3]``."""
    directions = torch.einsum("vij,hwj->vhwi", poses[:, :3, :3] @ torch.linalg.inv(K), pixels)
    directions = F.normalize(directions, dim=-1)
    origins = poses[:, None, None, :3, 3].expand_as(directions)
    return torch.cat((directions, torch.cross(origins, directions, dim=-1)), dim=-1)


CAMERA_TOKEN_GRID = 16    # rays per image side in a camera token's input
CAMERA_TOKEN_SLOTS = 4    # frames per view: an image, or the frames of one H3 video latent
CAMERA_TOKEN_SLOT_DIM = 6 * CAMERA_TOKEN_GRID ** 2 + 1
CAMERA_TOKEN_DIM = CAMERA_TOKEN_SLOTS * CAMERA_TOKEN_SLOT_DIM


FRAME_TOKEN_DIM = 6 * CAMERA_TOKEN_GRID ** 2   # frame tokens (10-24): one frame's rays on the token grid


def frame_token_features(view_c2w, frame_c2w, frame_intrinsics, height, width, *, reference_view=0, **normalization):
    """``[frames, FRAME_TOKEN_DIM]`` inputs of frame camera tokens (``diffsynth.nvs.camera_tokens``), one per frame.

    Each frame's rays [direction, origin x direction] at the centres of the ``CAMERA_TOKEN_GRID``² grid over the
    image (fixed in normalized image coordinates, as ``camera_token_features``), in the frame and scale
    ``normalize_cameras`` gives ``view_c2w`` with ``normalization`` (the cameras the run normalizes: every context and
    every latent's representative camera; image NVS: its views). The token then states the frame's absolute camera
    in the scene frame (with depth units: the first context at the origin, ``depth_factor`` x near depth as the unit),
    not its relation to another camera. A frame equal to one of ``view_c2w`` gets that camera's normalized rays.
    """
    if not isinstance(height, int) or not isinstance(width, int) or min(height, width) < 1:
        raise ValueError("Image dimensions must be positive integers")
    poses = normalize_cameras_like(view_c2w, frame_c2w, reference_view, **normalization)
    K = _intrinsics(frame_intrinsics, len(poses), poses.device)
    centers = (torch.arange(CAMERA_TOKEN_GRID, device=K.device, dtype=torch.float32) + .5) / CAMERA_TOKEN_GRID
    y, x = torch.meshgrid(centers * height, centers * width, indexing="ij")
    return _rays(poses, K, torch.stack((x, y, torch.ones_like(x)), dim=-1)).reshape(len(poses), FRAME_TOKEN_DIM)


def camera_token_features(c2w, intrinsics, height, width, *, reference_view=-1, groups=None):
    """``[views, CAMERA_TOKEN_DIM]`` inputs of the camera tokens, one per view.

    A view holds one to four frames: an image, or the frames of one H3 video latent. ``groups`` lists
    each view's frame indices in time order; None makes every frame its own view. Slot ``s`` holds
    frame ``s``'s rays at the centers of a fixed ``CAMERA_TOKEN_GRID``² grid over the image, then a one
    marking the slot present; missing slots are zero. The grid is fixed in normalized image
    coordinates, so every resolution and aspect ratio shares one input layout.

    Poses are normalized as for the additive rays: ``normalize_cameras`` over the first frame of every
    view (the frames whose rays the ray encoding uses), and the other frames with the same reference and
    scale. Without ``groups`` this is exactly ``normalize_cameras(c2w, reference_view)``.
    """
    if not isinstance(height, int) or not isinstance(width, int) or min(height, width) < 1:
        raise ValueError("Image dimensions must be positive integers")
    frames = _cameras(c2w)
    groups = [[index] for index in range(len(frames))] if groups is None else [[int(i) for i in g] for g in groups]
    if not groups or any(not 1 <= len(group) <= CAMERA_TOKEN_SLOTS or not all(0 <= i < len(frames) for i in group)
                         for group in groups):
        raise ValueError(f"Every view needs 1 to {CAMERA_TOKEN_SLOTS} valid frame indices")
    K = _intrinsics(intrinsics, len(frames), frames.device)
    firsts = frames[[group[0] for group in groups]]
    _, scale = normalize_cameras(firsts, reference_view)
    reference = firsts[reference_view]
    rotation = reference[:3, :3].T
    poses = frames.clone()
    poses[:, :3, :3] = rotation @ frames[:, :3, :3]
    poses[:, :3, 3] = (frames[:, :3, 3] - reference[:3, 3]) @ rotation.T / scale
    centers = (torch.arange(CAMERA_TOKEN_GRID, device=K.device, dtype=torch.float32) + .5) / CAMERA_TOKEN_GRID
    y, x = torch.meshgrid(centers * height, centers * width, indexing="ij")
    rays = _rays(poses, K, torch.stack((x, y, torch.ones_like(x)), dim=-1)).reshape(len(frames), -1)
    features = rays.new_zeros(len(groups), CAMERA_TOKEN_SLOTS, CAMERA_TOKEN_SLOT_DIM)
    for view, group in enumerate(groups):
        features[view, :len(group), :-1] = rays[group]
        features[view, :len(group), -1] = 1
    return features.reshape(len(groups), CAMERA_TOKEN_DIM)
