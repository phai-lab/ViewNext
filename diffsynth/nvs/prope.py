"""Camera PRoPE for the MiniMax-H3 NVS transformer.

PRoPE ("Cameras as Relative Positional Encoding", Li et al. 2025; reference
implementation github.com/liruilong940607/prope, MIT) multiplies attention
features by per-token camera projections so that a query/key logit depends on
``P_i P_j^-1``: queries use ``P^T``, keys and values ``P^-1`` and attention
outputs ``P``, each acting on consecutive 4-channel blocks.

H3's native RoPE rotates only the first ``6 * rope_inv_freq_len`` channels of
each head (96 of 128). As in SolarWM's H3 backend, the camera transform uses
the remaining channels, so native RoPE is untouched and identity projections
reproduce the pretrained attention exactly. Only visual rows are transformed;
text and Qwen rows keep their features.

Differences from SolarWM, chosen for calibrated multi-view data: intrinsics
default to the calibrated camera (normalized as in the reference PRoPE, with a
focal-length ceiling), projection matrices are formed in float32 and applied
in float32, and cameras use the same reference-view normalization as the
Plucker ray features. SolarWM's log-compressed translations (``logd4``) and
fixed Wan intrinsics are available as options.
"""

from dataclasses import asdict, dataclass

import torch

from .cameras import normalize_cameras, normalize_cameras_like

PROPE_TRANSLATIONS = ("logd4", "scale")
# "calibrated_short" (10-05): f and the principal point offset over the short side for both axes, so a camera reads
# the same on any canvas (equal to "calibrated" on squares); "calibrated" is the reference f/W, f/H.
PROPE_INTRINSICS = ("calibrated", "wan_fixed", "calibrated_short")
# SolarWM/Wan's shared normalized focal lengths (969.70 px on a 1920x1080 frame).
WAN_FIXED_FOCAL = (969.6969696969696 / 1920.0, 969.6969696969696 / 1080.0)
# What a token's transform describes. "camera": its view's projection P = lift(K) w2c, shared by the view's tokens
# (PRoPE). "ray" (10-06, the camera branch only): UCPE's relative ray encoding (Zhang et al., CVPR 2026,
# github.com/chengzhag/UCPE): each token's own world-to-ray transform, whose z axis is the token's viewing ray, so a
# logit depends on the two tokens' ray-to-ray transform, and the intrinsics enter through the rays (``ray_view_matrices``).
PROPE_RELATIVE = ("camera", "ray")


@dataclass(frozen=True)
class PropeConfig:
    """How cameras become PRoPE projections. Stored in adapter metadata.

    ``translation="logd4"`` maps a normalized camera translation ``t`` to
    ``t * log1p(|t|) / (4 |t|)`` after multiplying by ``camera_scale``;
    ``"scale"`` only multiplies. Large relative translations otherwise dominate
    the projective logits (see the 2026-09-13 PRoPE gradient blow-ups).
    ``focal_limit`` caps normalized focal lengths ``f/size``; ``focal_floor``
    raises small ones, bounding the ``1/f`` terms of ``P^-1`` for very wide
    fields of view (2026-09-22 TartanAir 360 spikes: every E step with gradient
    norm > 10 had ``f/size < 0.25``). ``None`` keeps calibrated wide focals.
    ``max_translation`` caps each camera's distance from the origin after the translation map (radially),
    bounding ``P`` and ``P^-1`` for broken scales: 10-05, a 1.7e-6 near-depth label put a camera at 5e5 depth
    units and the camera branch's gradient overflowed. ``None`` leaves translations as they are.
    ``relative`` picks camera (PRoPE) or ray (UCPE) transforms, see ``PROPE_RELATIVE``; rays use the calibrated
    pixel intrinsics as they are, so ``intrinsics`` and the focal bounds do not apply to them.
    """

    translation: str = "logd4"
    camera_scale: float = 1.0
    intrinsics: str = "calibrated"
    focal_limit: float = 4.0
    focal_floor: float | None = None
    max_translation: float | None = None
    relative: str = "camera"

    def __post_init__(self):
        if self.relative not in PROPE_RELATIVE:
            raise ValueError(f"PRoPE relative transforms must be one of {PROPE_RELATIVE}")
        if self.translation not in PROPE_TRANSLATIONS:
            raise ValueError(f"PRoPE translation must be one of {PROPE_TRANSLATIONS}")
        if self.intrinsics not in PROPE_INTRINSICS:
            raise ValueError(f"PRoPE intrinsics must be one of {PROPE_INTRINSICS}")
        for name in ("camera_scale", "focal_limit"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 < value < float("inf"):
                raise ValueError(f"PRoPE {name} must be a finite positive number")
        if self.focal_floor is not None and (type(self.focal_floor) not in (int, float)
                                             or not 0 < self.focal_floor <= self.focal_limit):
            raise ValueError("PRoPE focal_floor must be a positive number no larger than focal_limit")
        if self.max_translation is not None and (type(self.max_translation) not in (int, float)
                                                 or not 0 < self.max_translation < float("inf")):
            raise ValueError("PRoPE max_translation must be a finite positive number")

    def as_dict(self):
        result = asdict(self)
        # Keep earlier adapter metadata and resume signatures unchanged by default.
        if self.focal_floor is None:
            result.pop("focal_floor")
        if self.max_translation is None:
            result.pop("max_translation")
        if self.relative == "camera":
            result.pop("relative")
        return result

    @classmethod
    def from_dict(cls, value):
        return cls(**(value or {}))


def invert_se3(transforms):
    """Invert rigid 4x4 transforms without a generic matrix inverse."""
    rotation = transforms[..., :3, :3].transpose(-1, -2)
    output = torch.zeros_like(transforms)
    output[..., :3, :3] = rotation
    output[..., :3, 3] = -torch.einsum("...ij,...j->...i", rotation, transforms[..., :3, 3])
    output[..., 3, 3] = 1
    return output


def _rotation_quaternion(rotation):
    """Unit quaternions ``[..., 4]`` (w, x, y, z) with ``w >= 0`` of rotation matrices (Shepperd's method)."""
    m = rotation
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    candidates = torch.stack([
        torch.stack((1 + trace, m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]), -1),
        torch.stack((m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                     m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0]), -1),
        torch.stack((m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] + m[..., 0, 1],
                     1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 2, 1] + m[..., 1, 2]), -1),
        torch.stack((m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2],
                     1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]), -1)], dim=-2)
    # Row k is 4 * q_k * q; the row of the largest |q_k| is the well-conditioned one.
    pivot = torch.stack((trace, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]), -1).argmax(-1)
    quaternion = torch.take_along_dim(candidates, pivot[..., None, None], dim=-2).squeeze(-2)
    quaternion = torch.nn.functional.normalize(quaternion, dim=-1)
    return torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)


def _quaternion_rotation(quaternion):
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)), -1),
        torch.stack((2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)), -1),
        torch.stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)), dim=-2)


def blend_from_identity(matrices, strength):
    """Move ``[..., 2, 4, 4]`` (``T``, ``T^-1``) rigid transforms a fraction ``strength`` of the way from the identity.

    10-17 UCPE warm-in: ``T = [R | -R c]`` becomes ``[R(s) | -R(s) s c]``, ``R(s)`` turning by ``s`` times
    ``R``'s angle about its axis, so every intermediate transform stays rigid. ``strength`` 0 gives identity
    transforms, which reproduce the pretrained attention exactly; 1 returns ``matrices`` unchanged.
    """
    strength = float(strength)
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    if strength == 1:
        return matrices
    transform = matrices[..., 0, :, :].float()
    rotation = transform[..., :3, :3]
    centre = -torch.einsum("...ji,...j->...i", rotation, transform[..., :3, 3])
    quaternion = _rotation_quaternion(rotation)
    half = torch.atan2(quaternion[..., 1:].norm(dim=-1), quaternion[..., 0])   # half the rotation angle
    axis = torch.nn.functional.normalize(quaternion[..., 1:], dim=-1)
    blended = torch.cat((torch.cos(strength * half)[..., None], torch.sin(strength * half)[..., None] * axis), -1)
    output = torch.zeros_like(transform)
    output[..., :3, :3] = _quaternion_rotation(blended)
    output[..., :3, 3] = -torch.einsum("...ij,...j->...i", output[..., :3, :3], strength * centre)
    output[..., 3, 3] = 1
    return torch.stack((output, invert_se3(output)), dim=-3).to(matrices.dtype)


def _lift(intrinsics):
    output = intrinsics.new_zeros((*intrinsics.shape[:-2], 4, 4))
    output[..., :3, :3] = intrinsics
    output[..., 3, 3] = 1
    return output


def _invert_intrinsics(intrinsics):
    output = torch.zeros_like(intrinsics)
    output[..., 0, 0] = 1 / intrinsics[..., 0, 0]
    output[..., 1, 1] = 1 / intrinsics[..., 1, 1]
    output[..., 0, 2] = -intrinsics[..., 0, 2] / intrinsics[..., 0, 0]
    output[..., 1, 2] = -intrinsics[..., 1, 2] / intrinsics[..., 1, 1]
    output[..., 2, 2] = 1
    return output


def normalized_intrinsics(intrinsics, height, width, config):
    """Reference PRoPE normalization: ``f/size`` and centred principal point.

    Calibrated focals are clamped to ``[focal_floor, focal_limit]``.
    """
    count = len(intrinsics)
    output = torch.zeros(count, 3, 3, dtype=torch.float32)
    if config.intrinsics == "wan_fixed":
        output[:, 0, 0], output[:, 1, 1] = WAN_FIXED_FOCAL
    else:
        K = torch.as_tensor(intrinsics, dtype=torch.float32)
        if K.shape != (count, 3, 3) or not torch.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any():
            raise ValueError("PRoPE needs finite positive pixel intrinsics [views, 3, 3]")
        if not torch.allclose(K[:, 2], K.new_tensor([0, 0, 1]).expand(count, -1)) or (K[:, 0, 1] != 0).any():
            raise ValueError("PRoPE intrinsics must be no-skew pinhole matrices")
        if config.intrinsics == "calibrated_short":
            size = min(width, height)
            output[:, 0, 0] = (K[:, 0, 0] / size).clamp(min=config.focal_floor, max=config.focal_limit)
            output[:, 1, 1] = (K[:, 1, 1] / size).clamp(min=config.focal_floor, max=config.focal_limit)
            output[:, 0, 2] = (K[:, 0, 2] - width / 2) / size
            output[:, 1, 2] = (K[:, 1, 2] - height / 2) / size
        else:   # the reference expressions, unchanged
            output[:, 0, 0] = (K[:, 0, 0] / width).clamp(min=config.focal_floor, max=config.focal_limit)
            output[:, 1, 1] = (K[:, 1, 1] / height).clamp(min=config.focal_floor, max=config.focal_limit)
            output[:, 0, 2] = K[:, 0, 2] / width - 0.5
            output[:, 1, 2] = K[:, 1, 2] / height - 0.5
    output[:, 2, 2] = 1
    return output


def prope_view_matrices(c2w, intrinsics, height, width, *, reference_view=-1, config=None, **normalization):
    """Return float32 ``[views, 2, 4, 4]``: each view's ``P`` and ``P^-1``.

    ``P = lift(K) @ w2c`` maps world to normalized image coordinates, with world
    fixed to the (normalized) reference camera exactly as for Plucker rays.
    ``normalization`` passes ``normalize_cameras`` keywords (its frame and scale; the camera branch uses the
    depth unit); without them the cameras are normalized by the mean radius, as before.
    """
    config = config or PropeConfig()
    w2c = _mapped_w2c(c2w, reference_view, config, normalization)
    K = normalized_intrinsics(intrinsics, height, width, config)
    projection = _lift(K) @ w2c
    inverse = invert_se3(w2c) @ _lift(_invert_intrinsics(K))
    return torch.stack((projection, inverse), dim=1)


def ray_view_matrices(c2w, intrinsics, height, width, *, token_size=32, reference_view=-1, config=None,
                      slot_c2w=None, slot_intrinsics=None, grid=None, **normalization):
    """Return float32 ``[views, tokens, 2, 4, 4]``: each token's world-to-ray transform ``T`` and ``T^-1`` (UCPE).

    Token ``r * (width / token_size) + c`` of a view (row-major, as the DiT packs a view's 2x2 latent patches)
    looks along the ray through the centre of its ``token_size``-pixel cell, ``K^-1 [u, v, 1]``. Its ray frame
    (UCPE Eq. 6) has the ray as z, ``x = normalize(camera_down x z)`` and ``y = z x x``, at the camera centre;
    a ray along the optical axis gets the camera frame, so ``T = w2c`` there. Cameras are normalized and their
    translations mapped as for ``prope_view_matrices`` (``config``'s scale, map and cap). Rays never reach 90
    degrees off the optical axis for a pinhole camera, so the cross product cannot vanish.

    ``slot_c2w`` and ``slot_intrinsics`` (``[views, slots, 4, 4]`` and ``[views, slots, 3, 3]``: the cameras of a
    camera branch's frame slots, one per frame of a video latent) give ``[views, tokens, slots, 2, 4, 4]``: every
    slot's ray frames from its own camera, normalized in the frame and scale of ``c2w`` (``normalize_cameras_like``)
    and mapped alike, so a slot camera equal to its view's gives exactly that view's transforms.

    ``grid`` ``(rows, columns)`` (10-26 registers) replaces the token cells by that fixed grid of cells over the
    whole image, row-major, each looking through its centre ``((c + 0.5) / columns * width, (r + 0.5) / rows *
    height)``: the same normalized image points, so the same rays, at every resolution.
    """
    config = config or PropeConfig()
    if grid is not None:
        if len(grid) != 2 or any(type(n) is not int or n < 1 for n in grid):
            raise ValueError("A ray grid is (rows, columns) of positive integers")
    elif type(token_size) is not int or token_size < 1 or height % token_size or width % token_size:
        raise ValueError("The image size must be a multiple of the token size")
    if (slot_c2w is None) != (slot_intrinsics is None):
        raise ValueError("Frame slots need both their cameras and their intrinsics")
    if grid is None:
        rows = (torch.arange(height // token_size, dtype=torch.float32) + 0.5) * token_size
        columns = (torch.arange(width // token_size, dtype=torch.float32) + 0.5) * token_size
    else:
        rows = (torch.arange(grid[0], dtype=torch.float32) + 0.5) * (height / grid[0])
        columns = (torch.arange(grid[1], dtype=torch.float32) + 0.5) * (width / grid[1])
    v, u = torch.meshgrid(rows, columns, indexing="ij")
    pixels = torch.stack((u, v, torch.ones_like(u)), dim=-1).reshape(-1, 3)
    if slot_c2w is None:
        w2c = _mapped_w2c(c2w, reference_view, config, normalization)
        return _ray_frames(w2c, _pixel_intrinsics(intrinsics, len(w2c)), pixels)
    slot_c2w = torch.as_tensor(slot_c2w, dtype=torch.float32)
    slot_intrinsics = torch.as_tensor(slot_intrinsics, dtype=torch.float32)
    views = len(torch.as_tensor(c2w))
    if slot_c2w.ndim != 4 or slot_c2w.shape[0] != views or slot_c2w.shape[2:] != (4, 4) or not slot_c2w.shape[1]:
        raise ValueError("Frame-slot cameras must be [views, slots, 4, 4]")
    slots = slot_c2w.shape[1]
    if slot_intrinsics.shape != (views, slots, 3, 3):
        raise ValueError("Frame-slot intrinsics must be [views, slots, 3, 3]")
    poses = normalize_cameras_like(c2w, slot_c2w.flatten(0, 1), reference_view, **normalization)
    w2c = _map_translations(invert_se3(poses), config)
    frames = _ray_frames(w2c, _pixel_intrinsics(slot_intrinsics.flatten(0, 1), len(w2c)), pixels)
    return frames.unflatten(0, (views, slots)).transpose(1, 2).contiguous()


def _pixel_intrinsics(intrinsics, count):
    K = torch.as_tensor(intrinsics, dtype=torch.float32)
    if K.shape != (count, 3, 3) or not torch.isfinite(K).all() or (K[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("Ray transforms need finite positive pixel intrinsics [views, 3, 3]")
    if not torch.allclose(K[:, 2], K.new_tensor([0, 0, 1]).expand(count, -1)) or (K[:, 0, 1] != 0).any():
        raise ValueError("Ray transforms need no-skew pinhole intrinsics")
    return K


def _ray_frames(w2c, K, pixels):
    """``[cameras, tokens, 2, 4, 4]`` world-to-ray transforms and inverses of mapped ``w2c`` at ``pixels``."""
    count = len(w2c)
    directions = torch.einsum("vij,tj->vti", _invert_intrinsics(K), pixels)
    rotation = w2c[:, :3, :3].transpose(-1, -2)                                    # camera to world
    z = torch.nn.functional.normalize(torch.einsum("vij,vtj->vti", rotation, directions), dim=-1)
    down = rotation[:, None, :, 1].expand_as(z)                                    # the camera's y axis
    x = torch.nn.functional.normalize(torch.linalg.cross(down, z, dim=-1), dim=-1)
    y = torch.linalg.cross(z, x, dim=-1)
    centre = -torch.einsum("vij,vj->vi", rotation, w2c[:, :3, 3])[:, None].expand_as(z)
    world_to_ray = torch.zeros(count, len(pixels), 4, 4)
    world_to_ray[..., :3, :3] = torch.stack((x, y, z), dim=-2)
    world_to_ray[..., :3, 3] = -torch.einsum("vtij,vtj->vti", world_to_ray[..., :3, :3], centre)
    world_to_ray[..., 3, 3] = 1
    return torch.stack((world_to_ray, invert_se3(world_to_ray)), dim=2)


def _mapped_w2c(c2w, reference_view, config, normalization):
    """World-to-camera transforms of the normalized cameras, translations scaled, mapped and capped by ``config``."""
    poses, _ = normalize_cameras(c2w, reference_view, **normalization)
    return _map_translations(invert_se3(poses), config)


def _map_translations(w2c, config):
    """Scale, map (logd4) and cap the translations of ``[..., 4, 4]`` world-to-camera transforms, in place."""
    translation = w2c[..., :3, 3] * config.camera_scale
    if config.translation == "logd4":
        radius = translation.norm(dim=-1, keepdim=True)
        scale = torch.where(radius > 0, torch.log1p(radius) / (4 * radius.clamp_min(1e-12)),
                            torch.zeros_like(radius))
        translation = translation * scale
    if config.max_translation is not None:
        # |w2c translation| is the camera centre's distance from the origin.
        radius = translation.norm(dim=-1, keepdim=True)
        translation = translation * (config.max_translation / radius.clamp_min(config.max_translation))
    w2c[..., :3, 3] = translation
    return w2c


def camera_prope_inputs(view_matrices, tokens_per_view, index):
    """Token-aligned PRoPE transforms for the DiT.

    ``view_matrices`` is one tensor per scene, in the same scene/view order as the packed visual rows ``index``;
    every view owns ``tokens_per_view`` consecutive rows. A ``[V, 2, 4, 4]`` tensor gives every row of a view
    its view's transforms (``prope_view_matrices``), a ``[V, tokens_per_view, 2, 4, 4]`` one each row its own
    (``ray_view_matrices``), and a ``[V, tokens_per_view, slots, 2, 4, 4]`` one each row one per frame slot (a camera
    branch's frame slots); then every row gets ``[slots, 4, 4]`` transforms, and a scene without slots in the same
    packing its one transform in every slot.
    """
    tensors = [view_matrices] if torch.is_tensor(view_matrices) else list(view_matrices)
    counts = [tokens_per_view] * len(tensors) if isinstance(tokens_per_view, int) else list(tokens_per_view)
    if not tensors or len(counts) != len(tensors) or any(
            m.shape[-3:] != (2, 4, 4) or not (m.ndim == 4 or m.ndim in (5, 6) and m.shape[1] == count)
            for m, count in zip(tensors, counts)):
        raise ValueError("PRoPE matrices must be one [views, 2, 4, 4], [views, tokens per view, 2, 4, 4] or "
                         "[views, tokens per view, slots, 2, 4, 4] tensor per scene")
    slots = {m.shape[2] for m in tensors if m.ndim == 6}
    if len(slots) > 1:
        raise ValueError("Packed scenes must share one frame-slot count")

    def per_row(m, count):
        m = m.to(device=index.device, dtype=torch.float32)
        m = m.repeat_interleave(count, 0) if m.ndim == 4 else m.flatten(0, 1)
        return m[:, None].expand(-1, *slots, -1, -1, -1) if slots and m.ndim == 4 else m

    rows = torch.cat([per_row(m, count) for m, count in zip(tensors, counts)])
    if len(rows) != index.numel():
        raise ValueError("PRoPE views do not match the packed visual rows")
    projection, inverse = rows.unbind(-3)
    return dict(index=index, query=projection.transpose(-1, -2).contiguous(), key_value=inverse, output=projection)


_ELEMENTWISE = False


def use_elementwise_transform(enabled=True):
    """Apply the 4x4 transforms as sixteen float32 multiply-adds instead of a batched matmul.

    Inside a compiled block they fuse with the surrounding casts and copies; the batched
    matmul ran as separate cuBLAS calls (TF32 under ``--tf32``), about 30 ms of a four-context
    step. Eagerly the multiply-adds are slower, so only whole-block compilation enables them.
    """
    global _ELEMENTWISE
    _ELEMENTWISE = bool(enabled)


def _transform4(matrices, blocks):
    # One matrix per row ([n, 4, 4] on blocks [n, heads, p, 4]) or per row and frame slot ([n, slots, 4, 4] on blocks
    # [n, heads / slots, slots, p, 4]).
    parts = blocks.unbind(-1)
    weights = matrices[:, None, None] if matrices.ndim == 3 else matrices[:, None, :, None]
    return torch.stack([weights[..., i, 0] * parts[0] + weights[..., i, 1] * parts[1]
                        + weights[..., i, 2] * parts[2] + weights[..., i, 3] * parts[3] for i in range(4)], dim=-1)


class _ElementwiseTransform(torch.autograd.Function):
    """``matrices @ blocks`` per row in float32 multiply-adds, from and to the features' dtype.

    Casting inside keeps the float32 rows out of the autograd graph: compiled blocks otherwise
    saved them for backward (+5.7 GiB at seven contexts), which needs only the matrices.
    """

    @staticmethod
    def forward(ctx, matrices, blocks):
        ctx.save_for_backward(matrices)
        return _transform4(matrices, blocks.float()).to(blocks.dtype)

    @staticmethod
    def backward(ctx, grad):
        matrices, = ctx.saved_tensors
        return None, _transform4(matrices.transpose(-1, -2), grad.float()).to(grad.dtype)


def _expand4(matrices, blocks):
    # Every slot's matrix ([n, slots, 4, 4]) on every head's blocks ([n, heads, p, 4]): [n, slots, heads, p, 4], each
    # entry the multiply-adds of _transform4 in the same order.
    parts = blocks[:, None].unbind(-1)
    weights = matrices[:, :, None, None]
    return torch.stack([weights[..., i, 0] * parts[0] + weights[..., i, 1] * parts[1]
                        + weights[..., i, 2] * parts[2] + weights[..., i, 3] * parts[3] for i in range(4)], dim=-1)


class _ElementwiseExpand(torch.autograd.Function):
    """``_ElementwiseTransform`` with every slot's matrix on every head (``expand_camera_prope``); backward sums the
    slots' ``M^T grad``. Like it, it keeps the float32 rows out of the autograd graph."""

    @staticmethod
    def forward(ctx, matrices, blocks):
        ctx.save_for_backward(matrices)
        return _expand4(matrices, blocks.float()).to(blocks.dtype)

    @staticmethod
    def backward(ctx, grad):
        matrices, = ctx.saved_tensors
        parts = grad.float().unbind(-1)
        weights = matrices.transpose(-1, -2)[:, :, None, None]
        return None, torch.stack([(weights[..., i, 0] * parts[0] + weights[..., i, 1] * parts[1]
                                   + weights[..., i, 2] * parts[2] + weights[..., i, 3] * parts[3]).sum(1)
                                  for i in range(4)], dim=-1).to(grad.dtype)


def expand_camera_prope(features, matrices, start):
    """``features`` ``[rows, heads, head_dim]`` once per frame slot of ``matrices`` ``[rows, slots, d, d]``:
    ``[rows, slots, heads, head_dim]``, copy ``j`` with slot ``j``'s transform on channels ``[start:]`` of every head.

    The camera branch's cross-phase keys and values (10-24, ``diffsynth.nvs.camera_branch``). Copy ``j`` is
    ``apply_camera_prope(features, matrices[:, j], all rows, start)``, computed by one broadcast transform over the
    slots (the elementwise one under ``use_elementwise_transform``, entry for entry the same multiply-adds) and without
    that function's row gather and write-back, which the branch does not need: inductor refused the backward graph of
    four write-backs whose gradients were slices of a stacked copy (a ``copy_`` into a fresh buffer).
    """
    count, heads, width = features[..., start:].shape
    slots, size = matrices.shape[1], matrices.shape[-1]
    if matrices.ndim != 4:
        raise ValueError("Slot copies need [rows, slots, d, d] transforms")
    blocks = features[..., start:].reshape(count, heads, width // size, size)
    if _ELEMENTWISE and size == 4:
        transformed = _ElementwiseExpand.apply(matrices, blocks)
    else:
        transformed = torch.einsum("nsij,nhpj->nshpi", matrices, blocks.float()).to(features.dtype)
    transformed = transformed.reshape(count, slots, heads, width)
    return torch.cat((features[:, None, :, :start].expand(count, slots, heads, start), transformed), dim=-1)


def apply_camera_prope(features, matrices, index, start, span=None):
    """Apply per-row 4x4 transforms (or ``d x d`` ones, ``d`` from ``matrices``: the camera branch's 16x16
    second-order transforms, 10-20) to channels ``[start:]`` of ``index`` rows, in blocks of ``d`` channels.

    ``features`` is ``[tokens, heads, head_dim]``; the math runs in float32. ``matrices`` is ``[rows, d, d]``, or
    ``[rows, slots, d, d]`` with frame slots (10-23, a camera branch's frame slots): head ``h`` takes slot
    ``h % slots``. ``span`` is ``(first, count)`` when ``index`` is exactly that contiguous range: the result is the
    same, but slicing the rows lets backward copy their gradients where a gather has to scatter-add them.
    """
    rows = features.index_select(0, index) if span is None else features.narrow(0, *span)
    count, heads, width = rows[..., start:].shape
    size = matrices.shape[-1]
    if matrices.ndim == 4:   # frame slots: head h = g * slots + s
        slots = matrices.shape[1]
        if heads % slots:
            raise ValueError("Frame slots must divide the attention heads")
        shape, equation = (count, heads // slots, slots, width // size, size), "nsij,ngspj->ngspi"
    else:
        shape, equation = (count, heads, width // size, size), "nij,nhpj->nhpi"
    if _ELEMENTWISE and size == 4:
        blocks = rows[..., start:].reshape(shape)
        transformed = _ElementwiseTransform.apply(matrices, blocks).reshape(count, heads, width)
    else:
        blocks = rows[..., start:].float().reshape(shape)
        transformed = torch.einsum(equation, matrices, blocks).reshape(count, heads, width)
    rows = torch.cat((rows[..., :start], transformed.to(features.dtype)), dim=-1)
    # Writing back by index needs no atomics either way. Slicing the tail instead would create a
    # 0- or 1-row tensor for some sequences, and Dynamo recompiles compiled blocks for those sizes;
    # slice_scatter avoided that but raised the seven-context peak by 5.3 GiB.
    return features.index_copy(0, index, rows)
