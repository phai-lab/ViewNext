"""Zero-initialized relative-camera attention branch: the "prope-branch" camera encoding (10-05).

Absolute camera inputs (rays, the camera AdaLN, PRoPE written into the pretrained attention's channels) make the
result depend on where the world origin is: the model leans on the camera at the identity (10-05 scale ablation,
camera-norm-lager-20261004: the context at the origin is matched best, the others worse). Relative encodings (GTA,
PRoPE, RayRoPE, UCPE) remove the origin by construction: a query/key logit depends only on the two cameras'
relative transform. Written into the pretrained attention (the "prope" encoding) PRoPE cannot start at zero and lost
to rays on bench v2 (−0.5 to −1.9 dB); UCPE adds its relative encoding to a pretrained video DiT as a separate
attention branch next to each block's self-attention, with a zero output layer.

Every DiT block gets one: its own ``heads`` heads of ``head_dim`` channels (default two of 64) read the block's
modulated attention input of the visual rows only (text rows carry no camera, and a camera-free row would make the
logits depend on the other row's absolute camera), attend within each scene, and add ``out(...)`` to the
self-attention output before the block's gate. Channels ``[:rope_dim]`` get 2D RoPE on the token's (row, column) in
its view (H3's RoPE base, without the time axis; every view sits at time zero), the rest PRoPE (``diffsynth.nvs.prope``):
queries ``P^T``, keys and values ``P^-1``, outputs ``P``, so the branch is exactly invariant to a rigid change of the
world frame. With ``PropeConfig(relative="ray")`` (10-06) ``P`` is each token's own world-to-ray transform, UCPE's
relative ray encoding (``diffsynth.nvs.prope.ray_view_matrices``), and the branch is UCPE's spatial attention adapter
without its absolute (latitude/up) input. ``out`` starts at zero, so a new adapter starts as the pretrained H3 without any camera input, and the
branch layers draw no global random numbers (``qkv`` from a generator seeded with the block index), so a run gets
the same LoRA initialization and data draws as the other encodings.

A full-rank head costs about ``4 * hidden * head_dim`` parameters per block (2.75M for 128 channels of H3's 5376), so
the head count used to set the parameter count. With ``rank`` r > 0 (10-20) the projections are factored through
r-channel bottlenecks shared by all heads, like LoRA's A/B or DeepSeek-V2's compressed attention (MLA): ``qkv =
qkv_up(qkv_down(x))`` and ``out = out_up(out_down(o))``. Only ``qkv_down`` and ``out_up`` touch the hidden size, so a
block costs ``2 * hidden * r + 4 * heads * head_dim * r``: 8 heads of 128 at r = 128 take 1.9M instead of 22M. All
heads then read one r-dimensional projection of the input and write back a rank-r update. ``out_up`` starts at
zero; the other factors are drawn so that the q/k/v entries have the full-rank initialization's variance.

Second order (``order`` 2, 10-20). One logit of a 4-channel block is ``q^T M k`` with ``M = P_i P_j^-1 = [[R, t],
[0, 1]]``, the relative transform of the two tokens' ray frames: linear in (R, t), with no term holding both. A pure
rotation needs nothing else (``q = k = e_z`` gives the cosine between the two rays, at any depth), but matching a
point under a translation does: for depths lambda, mu along the two rays, ``-|mu R e_z + t - lambda e_z|^2 / 2`` has
the terms ``mu (R e_z).t`` and ``|t|^2`` (the epipolar constraint ``t.(e_z x R e_z) = 0`` is a product too). With
order 2 the UCPE channels come in blocks of 16 transformed by ``P (x) P`` (queries ``(P (x) P)^T``, keys and values
``(P (x) P)^-1``, outputs ``P (x) P``), a representation of the same group: a logit is ``q^T (M (x) M) k``, and
``(q1 (x) q2)^T (M (x) M)(k1 (x) k2) = (q1^T M k1)(q2^T M k2)``, so every product of two first-order terms (and,
through the homogeneous coordinate, every first-order term) is one bilinear logit. Still exactly relative, no new
parameters. GTA's appendix (Kronecker GTA) composes SE(3) with SO(2) the same way, not SE(3) with itself.

Frame slots (``frame_slots`` S, 10-23, one model for image and native video NVS). A native H3 video latent covers up
to four frames (H3's 4x temporal VAE). The heads split into S slots, head ``h`` in slot ``h % S``, and slot ``s`` of a
token takes the ray transforms of its latent's frame ``s`` (``diffsynth.nvs.video.latent_slot_frames``), so the branch
sees every frame's camera instead of only the first one's. A token with one camera (an image view, a context, a
one-frame latent) uses it in every slot: its transforms come as ``[rows, 4, 4]`` (or are repeated per slot), and the
branch computes exactly what it computes without slots. ``widen_camera_branch_state`` turns an adapter's ``H``-head
branch into an ``S * H``-head one with S slots that gives the same output wherever every slot holds the same camera:
new head ``S * j + s`` is a copy of head ``j`` that reads slot ``s``, and its output columns are scaled by ``1 / S``.
That keeps the output, not the training step: each output copy gets the original column's whole gradient, so the
copies are trained at ``1 / S`` of the rate to keep image NVS on the adapter's trajectory (``WIDENED_OUT_RATES``).

Gate (10-24, video camera dropout: run.py ``--video-camera-dropout``, after CameraCtrl II's null-camera samples). The
branch inputs may carry ``gate``, a 0-dim tensor that multiplies the branch's output: 0 gives the model without camera
information (as the ``camera_branch_off`` passes do), 1 the branch unchanged. The branch still runs at 0, so every branch
parameter stays in the autograd graph with a zero gradient: DDP without ``find_unused_parameters`` then sees the same
parameters on every rank although each rank draws its own dropout. A tensor rather than a Python flag keeps one compiled
block graph (``--compile-blocks``) for both values. Inputs without ``gate`` compute exactly what they did before.

Cross-phase keys (``key_phases`` "all", 10-24; run.py ``--camera-branch-key-phases``). With frame slots, head group
``s`` uses frame ``s``'s camera for its queries AND its keys ("slot"), so between two 4-frame latents only the four
same-phase pairs (frame 1 with 5, 2 with 6, ...) enter a logit, 12 of the 16 phase pairs never do, and inside one latent
query and key carry the same frame's camera: the relative poses of a latent's own frames (its in-group motion) reach no
logit at all (``P_i P_j^-1`` of two rays of one camera does not depend on that camera's pose). With "all" a head keeps
its query phase (slot ``h % S``, queries ``P^T`` and outputs ``P`` as before), and every visual row enters the attention
as S keys and values, copy ``j`` transformed by slot ``j``'s ``P^-1`` for every head
(``diffsynth.nvs.prope.expand_camera_prope``); a query attends to all S copies of every row of its scene (rows ``[row 0
copy 0..S-1, row 1 copy 0, ...]``, so a scene's keys stay contiguous: key bounds ``S * cu_seqlens``). All 16 phase
pairs, the 4x4 relations inside one latent included, then enter the logits, with no new parameters. Where a row's S slot
transforms are equal (contexts, one-frame latents, image views) its S copies are the same key with the same value, so
the softmax gives the row the weight one copy had under "slot": a scene whose rows all hold one camera gets exactly the
"slot" output, up to float rounding, and rows transformed as ``[rows, 4, 4]`` (image NVS) are not expanded at all. Cost:
S times the keys and values (and the branch's attention FLOPs) in every block; the default stays "slot", and adapters
without the key keep their behaviour and metadata.

Time channels (``time_dims`` T, 10-24; run.py ``--camera-branch-time-dims``). The branch's RoPE covers (row, column)
only, and H3's grid gives a 4-frame latent one time, its first frame's (``MiniMaxH3Unit_PackedSequenceBuilder.
_video_t_grid``: 5/3 time units per frame), so no logit tells which frame of a latent a slot's camera belongs to, or
how many frames apart a query and a key are. With T > 0 every head gets T more query and key channels (``time_q`` and
``time_k``, projections of what ``qkv`` reads: the bottleneck of a low-rank branch) under a RoPE of frame-exact times.
A video packing gives every visual row its latent's frame times (``img_frame_times`` of
``diffsynth.nvs.video.build_video_packed``: frame j of a 4-frame latent at the latent's time + 5j/3; a context or a
one-frame latent at its own time in every column); a query of slot s takes the time of the frame slot s's camera comes
from (column ``s * 4 // S``, the frame ``latent_slot_frames`` gives the slot), its keys the same under "slot", and key
copy j that of frame j's column under "all", so with cross-phase keys a logit sees the exact frame offset of query and
key (on top of their cameras). Frequencies (``time_inverse_frequencies``): the fastest T/2 of H3's own temporal RoPE
frequencies, ``10000^(-i/16)`` (``MiniMaxH3Rope`` with H3's 16 per axis; the branch's 64-channel 2D RoPE uses the
same per spatial axis), in H3 time units: the fastest pair turns 1 radian per unit, 1.67 per frame; at T = 16 the
slowest (i = 7) turns 0.03 per frame and 5.2 radians over the longest training span (8 contexts on frames 0-119 and a
39-frame clip from frame 136), so the slow pairs tell apart what the fast ones wrap around. Values take no time
channels: queries, keys and values are zero-padded to one head size of the attention kernels (``_kernel_width``: 192
for 128 + 16), the output keeps the first ``head_dim`` channels and the softmax scale stays ``head_dim^-0.5``.
``time_q`` starts at zero and ``time_k`` small and random (its own generator, so ``qkv`` is drawn as before): a new
branch computes what it computes without time channels (up to the kernels' rounding over the wider heads), and the
gradient reaches ``time_q`` first. Rows without frame times (image packings, so image NVS and the image steps of joint
training) run exactly the branch without time channels; a zero term keeps the time weights in the autograd graph
(zero gradients), as the gate keeps the branch's, so DDP sees every parameter on image steps too. A trained adapter's
image mode is therefore the branch without its time channels, whatever they learned. T = 0 adds nothing: no
parameter, no metadata or signature key, the same computation.

Phase tokens (``key_phases`` "tokens", 10-25 framecompose, the user's design). Every visual row enters the attention as
S tokens, copy s with slot s's ray transform (and, with time channels, slot s's frame time), as queries and as keys and
values; all ``S x rows`` tokens of a scene attend to each other; ``heads`` are the heads of every copy, one set of
weights for all copies; the S copies' outputs of a row are concatenated (``S x heads x head_dim``) and the output
projection maps them back to the row. The concatenation is laid out [head, copy, channel], so copy s of head j sits
where head ``S * j + s`` of an ``S x heads``-head "all" branch writes (``widen_camera_branch_state``'s layout): with q/k/v
(and time) weights tied over each head's S copies such a branch computes exactly this. Rows whose slots hold one camera
(contexts, one-frame latents) give S equal copies; image rows (``[rows, 4, 4]`` transforms) run one copy, whose output
fills all S places, which is what S equal copies give (each row's S equal keys keep its softmax weight). Cost: the
branch attention of an "all" branch with S x heads heads (S x rows queries, S x rows keys, ``heads`` heads each); the
output projection reads ``S x heads x head_dim`` channels.
"""

import torch
from torch import nn

from ..models.minimax_h3_dit import _apply_rope, _rotate_half, _sdpa_varlen_attention, _sdpa_varlen_attention_qk
from .prope import apply_camera_prope, expand_camera_prope

# Two heads of 64 channels (fused attention kernels have no 32-channel head size), each half 2D RoPE and half PRoPE as in the
# PRoPE paper (Eq. 17-19): 138M parameters over H3's 50 blocks, two attention patterns per block (10-05).
CAMERA_BRANCH_HEADS = 2
CAMERA_BRANCH_HEAD_DIM = 64
CAMERA_BRANCH_ROPE_DIM = 32
# Which frame slots a head's keys and values take (module docstring, 10-24): "slot", the head's own (frame slot h % S,
# as its queries), or "all": every row as S keys, one per slot; "tokens" (10-25): every row as S query and key tokens,
# the heads shared by the copies and their outputs concatenated.
KEY_PHASES = ("slot", "all", "tokens")
# Time channels (module docstring, 10-24): H3's temporal RoPE frequencies per axis (its rope_inv_freq_len), of which the
# branch takes the fastest T/2 (theta 10000 over T/2 frequencies beyond 16 pairs); the head sizes of fused attention
# kernels, to which time-channel heads are zero-padded (one width for queries, keys and values; FA2 and the torch path
# take any width); the widest the kernels take.
TIME_ROPE_FREQUENCIES = 16
KERNEL_HEAD_SIZES = (64, 96, 128, 192, 256)
TIME_KEY_INIT = 0.1   # time_k's initial scale relative to the qkv projections' (fan_in^-1/2)


def camera_branch_spec(heads=CAMERA_BRANCH_HEADS, head_dim=CAMERA_BRANCH_HEAD_DIM, rope_dim=CAMERA_BRANCH_ROPE_DIM,
                       rank=0, order=1, frame_slots=1, key_phases="slot", time_dims=0):
    """Adapter metadata fixing the branch's shape. Full-rank (rank 0), first-order branches without frame slots omit
    those keys, branches whose heads take their own slot's keys (key phases "slot") omit ``key_phases``, and branches
    without time channels omit ``time_dims``, so their metadata is unchanged."""
    _check(heads, head_dim, rope_dim, rank, order, frame_slots, key_phases, time_dims)
    spec = dict(kind="parallel_prope_attention", heads=heads, head_dim=head_dim, rope_dim=rope_dim,
                rope_axes="hw", rows="visual", out_init="zero")
    if rank:
        spec["rank"] = rank
    if order != 1:
        spec["order"] = order
    if frame_slots != 1:
        spec["frame_slots"] = frame_slots
    if key_phases != "slot":
        spec["key_phases"] = key_phases
    if time_dims:
        spec["time_dims"] = time_dims
    return spec


def time_inverse_frequencies(time_dims, device=None):
    """The time channels' ``T / 2`` RoPE frequencies (module docstring): ``10000^(-i / 16)``, H3's own temporal ones
    (``MiniMaxH3Rope._build_inv_freq`` with 16 per axis, the same float32 expression), for up to 16 pairs."""
    pairs = time_dims // 2
    steps = torch.arange(pairs, dtype=torch.float32, device=device)
    return 1.0 / (10000.0 ** (steps / max(pairs, TIME_ROPE_FREQUENCIES)))


def _kernel_width(channels):
    """The head size a branch head with time channels is zero-padded to: the smallest fused-kernel head size."""
    return next(size for size in KERNEL_HEAD_SIZES if size >= channels)


def _check(heads, head_dim, rope_dim, rank=0, order=1, frame_slots=1, key_phases="slot", time_dims=0):
    if type(heads) is not int or heads < 1 or type(head_dim) is not int or type(rope_dim) is not int:
        raise ValueError("Camera branch heads and dimensions must be integers, with at least one head")
    if rope_dim < 0 or rope_dim % 4 or head_dim - rope_dim < 4 or (head_dim - rope_dim) % 4:
        raise ValueError("Camera branch RoPE channels must be a multiple of 4, leaving PRoPE a positive multiple of 4")
    if type(rank) is not int or rank < 0:
        raise ValueError("Camera branch rank must be a nonnegative integer (0 = full-rank projections)")
    if order not in (1, 2) or type(order) is not int:
        raise ValueError("Camera branch order must be 1 (4x4 transforms) or 2 (their 16x16 Kronecker squares)")
    if order == 2 and (head_dim - rope_dim) % 16:
        raise ValueError("Second-order camera branches need a multiple of 16 PRoPE channels per head")
    if type(key_phases) is not str or key_phases not in KEY_PHASES:
        raise ValueError(f"Camera branch key phases must be one of {KEY_PHASES}")
    if type(frame_slots) is not int or frame_slots < 1 or (heads % frame_slots and key_phases != "tokens"):
        raise ValueError("Camera branch frame slots must be a positive integer dividing the heads")
    if key_phases in ("all", "tokens") and frame_slots < 2:
        raise ValueError(f"Camera branch key phases {key_phases!r} (every frame slot's keys) need two or more frame "
                         "slots")
    if type(time_dims) is not int or time_dims < 0 or time_dims % 2:
        raise ValueError("Camera branch time dims must be a nonnegative even integer (0 = no time channels)")
    if time_dims and head_dim + time_dims > KERNEL_HEAD_SIZES[-1]:
        raise ValueError(f"Camera branch heads with time channels take at most {KERNEL_HEAD_SIZES[-1]} channels")


class CameraBranch(nn.Module):
    """One block's relative-camera attention; see the module docstring. ``forward`` returns ``[rows, hidden]``
    with zeros outside the visual rows."""

    def __init__(self, hidden_size, heads, head_dim, rope_dim, eps, *, seed, rank=0, order=1, frame_slots=1,
                 key_phases="slot", time_dims=0, device=None, dtype=None):
        super().__init__()
        _check(heads, head_dim, rope_dim, rank, order, frame_slots, key_phases, time_dims)
        self.heads, self.head_dim, self.rope_dim, self.rank, self.order = heads, head_dim, rope_dim, rank, order
        self.frame_slots, self.key_phases, self.time_dims = frame_slots, key_phases, time_dims
        inner = heads * head_dim
        # Phase tokens (10-25): the output projection reads the S copies' concatenated outputs.
        out_inner = inner * (frame_slots if key_phases == "tokens" else 1)
        linear = lambda inputs, outputs: nn.utils.skip_init(nn.Linear, inputs, outputs, bias=False, device=device,
                                                            dtype=dtype)
        generator = torch.Generator().manual_seed(seed)
        if rank:
            self.qkv_down, self.qkv_up = linear(hidden_size, rank), linear(rank, 3 * inner)
            self.out_down, self.out_up = linear(out_inner, rank), linear(rank, hidden_size)
            factors = ((self.qkv_down, hidden_size), (self.qkv_up, rank), (self.out_down, out_inner))
        else:
            self.qkv, self.out = linear(hidden_size, 3 * inner), linear(out_inner, hidden_size)
            factors = ((self.qkv, hidden_size),)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps, device=device, dtype=dtype)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps, device=device, dtype=dtype)
        if time_dims:   # 10-24 time channels (module docstring), registered last: earlier parameters keep their order
            self.time_q, self.time_k = linear(rank or hidden_size, heads * time_dims), linear(rank or hidden_size,
                                                                                               heads * time_dims)
        with torch.no_grad():
            for layer, fan_in in factors:
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator) * fan_in ** -0.5)
            (self.out_up if rank else self.out).weight.zero_()
            if time_dims:   # their own generator, so every other weight is drawn exactly as without them
                time_generator = torch.Generator().manual_seed(30_000 + seed)
                self.time_q.weight.zero_()
                self.time_k.weight.copy_(torch.randn(self.time_k.weight.shape, generator=time_generator)
                                         * TIME_KEY_INIT * (rank or hidden_size) ** -0.5)

    def forward(self, h, branch):
        rows = h.index_select(0, branch["index"]) if branch["span"] is None else h.narrow(0, *branch["span"])
        count = rows.shape[0]
        dtype = (self.qkv_down if self.rank else self.qkv).weight.dtype
        source = rows.to(dtype)
        if self.rank:   # the bottleneck every head (and every time channel) reads
            source = self.qkv_down(source)
        qkv = (self.qkv_up(source) if self.rank else self.qkv(source)).view(count, self.heads, 3, self.head_dim)
        q, k, v = (part.to(h.dtype) for part in (self.q_norm(qkv[:, :, 0]), self.k_norm(qkv[:, :, 1]), qkv[:, :, 2]))
        if self.rope_dim:
            q = torch.cat((_apply_rope(q[..., :self.rope_dim], branch["freqs"]), q[..., self.rope_dim:]), dim=-1)
            k = torch.cat((_apply_rope(k[..., :self.rope_dim], branch["freqs"]), k[..., self.rope_dim:]), dim=-1)
        local, span = branch["local"], (0, count)
        if self.key_phases != "tokens":   # phase tokens transform each query copy in _phase_tokens
            q = apply_camera_prope(q, branch["query"], local, self.rope_dim, span)
        keys = branch["key_value"]
        # 10-24 time channels (module docstring): [rows, S, T] RoPE angles of each row's slot times; None for rows
        # without frame times (image NVS), which run the branch without time channels.
        times = branch.get("time_freqs") if self.time_dims else None
        if times is not None:
            time_q, time_k = (layer(source).view(count, self.heads, self.time_dims).to(h.dtype)
                              for layer in (self.time_q, self.time_k))
            if self.key_phases != "tokens":
                time_q = self._slot_time_rope(time_q, times)
        if self.key_phases == "tokens":
            out = self._phase_tokens(q, k, v, branch, times, *((time_q, time_k) if times is not None else ()))
        elif self.key_phases == "all" and keys.ndim == 4:
            # 10-24 cross-phase keys (module docstring): copy j of every row takes slot j's transform in every head,
            # rows [row 0 copy 0..S-1, row 1 copy 0, ...] so each scene's keys stay contiguous (bounds S x cu_seqlens).
            slots = self.frame_slots
            if keys.shape[1] != slots:
                raise ValueError("Cross-phase keys need one key transform per frame slot of the branch")
            k, v = (expand_camera_prope(x, keys, self.rope_dim).flatten(0, 1) for x in (k, v))
            if times is not None:   # copy j at the time of slot j's frame, in every head
                q, k, v = self._with_time(q, k, v, time_q, _time_rope(time_k[:, None], times[:, :, None]).flatten(0, 1))
            out = _sdpa_varlen_attention_qk(q, k, v, cu_seqlens_q=branch["cu_seqlens"],
                                            cu_seqlens_k=branch["cu_seqlens"] * slots,
                                            softmax_scale=self.head_dim ** -0.5, max_seqlen_q=branch["max_seqlen"],
                                            max_seqlen_k=branch["max_seqlen"] * slots)
        else:
            k = apply_camera_prope(k, keys, local, self.rope_dim, span)
            v = apply_camera_prope(v, keys, local, self.rope_dim, span)
            if times is not None:   # a key at its head's slot time, as the queries
                q, k, v = self._with_time(q, k, v, time_q, self._slot_time_rope(time_k, times))
            out = _sdpa_varlen_attention(q, k, v, cu_seqlens=branch["cu_seqlens"], softmax_scale=self.head_dim ** -0.5,
                                         max_seqlen=branch["max_seqlen"])
        if times is not None and self.key_phases != "tokens":
            out = out[..., :self.head_dim]
        if self.key_phases != "tokens":   # phase tokens transform each copy's output in _phase_tokens
            out = apply_camera_prope(out, branch["output"], local, self.rope_dim, span)
        out = self._project_out(out.reshape(count, -1).to(dtype)).to(h.dtype)
        if self.time_dims and times is None:
            # Image NVS: no time channels. This zero keeps their weights in the autograd graph (zero gradients), so
            # DDP without find_unused_parameters sees every parameter on image steps as on video ones.
            out = out + (self.time_q.weight.sum() + self.time_k.weight.sum()).to(out.dtype) * 0
        gate = branch.get("gate")
        if gate is not None:   # 10-24 video camera dropout (module docstring): 0 drops the branch, its graph stays
            out = out * gate
        return h.new_zeros(h.shape).index_copy(0, branch["index"], out)

    def _phase_tokens(self, q, k, v, branch, times, time_q=None, time_k=None):
        """Phase tokens (module docstring, 10-25): ``[rows, heads, S, head_dim]``, copy s of every head attending as
        slot s's token over all S copies of every row of its scene, transformed back by slot s's output transform."""
        count, slots = q.shape[0], self.frame_slots
        local, span = branch["local"], (0, count)
        if branch["key_value"].ndim == 3:
            # One camera per row (image NVS): one copy, its output in all S places (S equal copies give the same).
            q = apply_camera_prope(q, branch["query"], local, self.rope_dim, span)
            k, v = (apply_camera_prope(x, branch["key_value"], local, self.rope_dim, span) for x in (k, v))
            out = _sdpa_varlen_attention(q, k, v, cu_seqlens=branch["cu_seqlens"], softmax_scale=self.head_dim ** -0.5,
                                         max_seqlen=branch["max_seqlen"])
            out = apply_camera_prope(out, branch["output"], local, self.rope_dim, span)
            return out[:, :, None].expand(count, self.heads, slots, self.head_dim)
        if branch["key_value"].shape[1] != slots:
            raise ValueError("Phase tokens need one transform per frame slot of the branch")
        # [rows, S, heads, head_dim]: copy s with slot s's transform; tokens [row 0 copy 0..S-1, row 1 copy 0, ...],
        # so a scene's tokens stay contiguous (bounds S x cu_seqlens).
        q = expand_camera_prope(q, branch["query"], self.rope_dim)
        k, v = (expand_camera_prope(x, branch["key_value"], self.rope_dim) for x in (k, v))
        if times is not None:   # copy s at slot s's frame time, as query and as key
            q, k, v = self._with_time(q, k, v, _time_rope(time_q[:, None], times[:, :, None]),
                                      _time_rope(time_k[:, None], times[:, :, None]))
        out = _sdpa_varlen_attention(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                                     cu_seqlens=branch["cu_seqlens"] * slots, softmax_scale=self.head_dim ** -0.5,
                                     max_seqlen=branch["max_seqlen"] * slots)[..., :self.head_dim]
        # [rows, heads x S, head_dim] with head j's copy s at j * S + s: apply_camera_prope's slot h % S is s.
        out = out.view(count, slots, self.heads, self.head_dim).transpose(1, 2).reshape(count, self.heads * slots,
                                                                                         self.head_dim)
        return apply_camera_prope(out, branch["output"], local, self.rope_dim, span)

    def _slot_time_rope(self, features, times):
        """``[rows, heads, T]`` time channels rotated by their head's slot time (head ``h`` in slot ``h % S``)."""
        count, slots = features.shape[0], self.frame_slots
        return _time_rope(features.view(count, self.heads // slots, slots, self.time_dims), times[:, None]).view(
            count, self.heads, self.time_dims)

    def _with_time(self, q, k, v, time_q, time_k):
        """Queries and keys with their time channels appended, and values, zero-padded to one kernel head size (the
        widths are the branch's Python ints, so a compiled block keeps one graph for any row count)."""
        width = _kernel_width(self.head_dim + self.time_dims)
        tail = width - self.head_dim - self.time_dims
        q, k = (torch.cat((x, time) + ((x.new_zeros(*x.shape[:-1], tail),) if tail else ()), dim=-1)
                for x, time in ((q, time_q), (k, time_k)))
        return q, k, torch.cat((v, v.new_zeros(*v.shape[:-1], width - self.head_dim)), dim=-1)

    def _project_in(self, x):
        return self.qkv_up(self.qkv_down(x)) if self.rank else self.qkv(x)

    def _project_out(self, x):
        return self.out_up(self.out_down(x)) if self.rank else self.out(x)


def _time_rope(features, freqs):
    """Rotate ``features`` [..., T] by ``freqs`` (angles ``[..., T]`` as ``cat(a, a)``, broadcast against them) in H3's
    rotate-half convention (``_apply_rope``: cos and sin in the features' dtype)."""
    return features * torch.cos(freqs).to(features.dtype) + _rotate_half(features) * torch.sin(freqs).to(features.dtype)


def camera_branch_inputs(camera_prope, img_pos, img_position_ids, cu_seqlens, rope_dim, device, order=1,
                         frame_slots=1, time_dims=0, frame_times=None):
    """The branch's per-forward inputs from token-aligned PRoPE transforms (``camera_prope_inputs``); with ``order`` 2
    the 16x16 Kronecker squares of the transforms, computed once here for every block.

    ``cu_seqlens`` bounds the scenes of the packed sequence; the branch's segments hold each scene's visual rows,
    which must come in increasing row order. RoPE angles use each visual row's (row, column) position id.
    The transforms are ``[rows, 4, 4]`` (one camera per row, used by every head) or, for a branch with
    ``frame_slots`` S > 1, ``[rows, S, 4, 4]`` (see the module docstring).
    A branch with ``time_dims`` T > 0 (10-24) also gets ``time_freqs``, the ``[rows, S, T]`` RoPE angles of every row's
    slot times, from ``frame_times`` (``[rows, frames]``: the H3 time of each frame of the row's latent, a video
    packing's ``img_frame_times``; slot s reads column ``s * frames // S``). Without ``frame_times`` (image packings)
    there are none and the branch runs without its time channels; rows with per-slot transforms (video) need them.
    The checks and Python sizes here read tensor values, so the NVS model function calls this before the DiT
    (10-06: --compile-full traces the whole DiT); the result is marked ``prepared`` and passed as ``camera_prope``.
    """
    index = camera_prope["index"].to(device=device, dtype=torch.long).view(-1)
    if not torch.equal(index, img_pos.to(device)):
        raise ValueError("Camera branch rows must be the packed visual rows, in order")
    count = index.numel()
    if count == 0 or (count > 1 and not bool((index[1:] > index[:-1]).all())):
        raise ValueError("Camera branch needs visual rows in increasing order")
    # 10-27: contiguous, so every step hands compiled blocks the same strides. Some image steps' transforms came
    # as strided views (stride 32 for [rows, 4, 4]); a stride guard then retraced every block on that rank (40-50 s)
    # while the other ranks waited. A no-op for contiguous tensors.
    matrices = {key: camera_prope[key].to(device=device, dtype=torch.float32).contiguous()
                for key in ("query", "key_value", "output")}
    allowed = [(count, 4, 4)] + ([(count, frame_slots, 4, 4)] if frame_slots > 1 else [])
    if any(tuple(value.shape) not in allowed for value in matrices.values()):
        raise ValueError(f"Camera branch transforms must be [visual rows, 4, 4]"
                         f"{', or [visual rows, frame slots, 4, 4] with its frame slots' if frame_slots > 1 else ''}")
    if order == 2:   # (A (x) B)[(a, c), (b, d)] = A[a, b] B[c, d]
        matrices = {key: torch.einsum("...ab,...cd->...acbd", value, value).reshape(*value.shape[:-2], 16, 16)
                    for key, value in matrices.items()}
    first = int(index[0])
    contiguous = torch.equal(index, torch.arange(first, first + count, device=device, dtype=index.dtype))
    segments = torch.searchsorted(index, cu_seqlens.to(device=device, dtype=index.dtype)).to(torch.int32)
    max_seqlen = int((segments[1:] - segments[:-1]).max())
    freqs = None
    if rope_dim:
        position = img_position_ids[0].to(device=device, dtype=torch.float32).index_select(0, index)[:, 1:3]
        quarter = rope_dim // 4
        inv_freq = 1.0 / (10000.0 ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
        half = torch.cat((position[:, :1] * inv_freq, position[:, 1:] * inv_freq), dim=-1)
        freqs = torch.cat((half, half), dim=-1)
    times = {}
    if time_dims and frame_times is not None:
        frame_times = frame_times.to(device=device, dtype=torch.float32)
        row_time = img_position_ids[0].to(device=device, dtype=torch.float32).index_select(0, index)[:, 0]
        if frame_times.ndim != 2 or frame_times.shape[0] != count or not frame_times.shape[1]:
            raise ValueError("Frame times must be [visual rows, frames of a latent]")
        if not torch.equal(frame_times[:, 0], row_time):
            raise ValueError("A row's first frame time must be its time position (the frame times belong to another "
                             "packing)")
        columns = torch.arange(frame_slots, device=device) * frame_times.shape[1] // frame_slots
        angles = frame_times.index_select(1, columns)[..., None] * time_inverse_frequencies(time_dims, device)
        times["time_freqs"] = torch.cat((angles, angles), dim=-1)
    elif time_dims and matrices["key_value"].ndim == 4:
        raise ValueError("The camera branch's time channels need the frame times of video rows (a video packing's "
                         "img_frame_times, diffsynth.nvs.video.build_video_packed)")
    return dict(matrices, index=index, span=(first, count) if contiguous else None,
                local=torch.arange(count, device=device), cu_seqlens=segments, max_seqlen=max_seqlen, freqs=freqs,
                prepared=True, **times)


def enable_camera_branch(dit, *, heads=CAMERA_BRANCH_HEADS, head_dim=CAMERA_BRANCH_HEAD_DIM,
                         rope_dim=CAMERA_BRANCH_ROPE_DIM, rank=0, order=1, frame_slots=1, key_phases="slot",
                         time_dims=0, device=None, dtype=None):
    """Attach a zero-output ``camera_branch`` to every DiT block (block ``i``'s projections seeded with ``i``).

    Idempotent for the same shape; another shape replaces the branches (time channels, 10-24, are part of the shape:
    they add parameters). Returns the branches and whether they were created here.
    """
    _check(heads, head_dim, rope_dim, rank, order, frame_slots, key_phases, time_dims)
    existing = getattr(dit.blocks[0], "camera_branch", None)
    # Phase tokens (10-25) widen the output projection to the S copies: part of the shape.
    shape = (heads, head_dim, rope_dim, rank, order, time_dims, frame_slots if key_phases == "tokens" else 0)
    created = existing is None or ((existing.heads, existing.head_dim, existing.rope_dim, existing.rank, existing.order,
                                    existing.time_dims,
                                    existing.frame_slots if existing.key_phases == "tokens" else 0) != shape)
    if created:
        parameter = next(dit.parameters())
        device, dtype = device or parameter.device, dtype or parameter.dtype
        eps = dit.blocks[0].attn.q_norm.eps
        for index, block in enumerate(dit.blocks):
            block.camera_branch = CameraBranch(dit.hidden_size, heads, head_dim, rope_dim, eps, seed=index, rank=rank,
                                               order=order, frame_slots=frame_slots, key_phases=key_phases,
                                               time_dims=time_dims, device=device, dtype=dtype)
    else:   # the slot count and the key phases only route cameras to heads and keys; the weights stay
        for block in dit.blocks:
            block.camera_branch.frame_slots, block.camera_branch.key_phases = frame_slots, key_phases
    return [block.camera_branch for block in dit.blocks], created


def disable_camera_branch(dit):
    for block in dit.blocks:
        if hasattr(block, "camera_branch"):
            del block.camera_branch


# Parameters of a branch, by how they depend on the heads: input-side rows laid out [head, q/k/v, dim] (qkv, or
# qkv_up of a low-rank branch) and output-side columns laid out [head, dim] (out, or out_down).
_HEAD_ROWS = ("qkv", "qkv_up")
_HEAD_COLUMNS = ("out", "out_down")
WIDENING_RULE = "repeat_heads_per_frame_slot"


def widen_camera_branch_state(state, *, heads, head_dim, frame_slots):
    """An adapter state's ``heads``-head camera branches as ``frame_slots * heads``-head ones with ``frame_slots`` frame
    slots, giving the same output wherever every slot of a token holds the same camera.

    New head ``frame_slots * j + s`` (slot ``s``) is a copy of head ``j``: its query/key/value rows of ``qkv`` (or
    ``qkv_up``) are head ``j``'s, and its columns of ``out`` (or ``out_down``) are head ``j``'s divided by
    ``frame_slots``, so the copies of a head sum back to it. The normalizations and the head-free factors of a low-rank
    branch (``qkv_down``, ``out_up``) are unchanged. Other tensors pass through. Shapes are checked, so a state
    that is not an ``heads``-head branch is an error rather than a reshaped one.
    """
    if type(frame_slots) is not int or frame_slots < 2 or type(heads) is not int or heads < 1:
        raise ValueError("Widening needs at least two frame slots and a positive head count")
    widened, seen = {}, 0
    for key, value in state.items():
        parts = key.split(".")
        if ".camera_branch." not in key or parts[-1] != "weight" or parts[-2] not in (*_HEAD_ROWS, *_HEAD_COLUMNS):
            widened[key] = value
            continue
        if parts[-2] in _HEAD_ROWS:
            if value.ndim != 2 or value.shape[0] != 3 * heads * head_dim:
                raise ValueError(f"{key}: {tuple(value.shape)} is not a {heads}-head q/k/v projection")
            rows = value.reshape(heads, 3 * head_dim, value.shape[1])
            widened[key] = rows.repeat_interleave(frame_slots, dim=0).reshape(-1, value.shape[1]).contiguous()
        else:
            if value.ndim != 2 or value.shape[1] != heads * head_dim:
                raise ValueError(f"{key}: {tuple(value.shape)} is not a {heads}-head output projection")
            columns = value.reshape(value.shape[0], heads, head_dim)
            widened[key] = (columns.repeat_interleave(frame_slots, dim=1) / frame_slots).reshape(value.shape[0], -1)
        seen += 1
    if not seen or seen % 2:
        raise ValueError("The state holds no complete camera branches to widen")
    return widened


# How a widened branch's output projection trains (10-24 review of uv-kf32). Wherever a token's slots hold one camera
# (every image NVS token), the ``frame_slots`` copies of a head see the same input, so every copy of its ``out_down``
# (``out``) columns gets the gradient the original head's columns would get, whole: the 1/S scale of the copies does not
# enter it. Each copy then takes the original column's AdamW step (plain SGD's too), and the copies' sum, which is what
# image NVS computes, moves S times as fast: uv-kf32 trained its image mode's branch output at 4x the rate of the
# kdub8r128 run it continued. Its q/k/v copies do not have this: their gradients are 1/S of the original's, which
# Adam's normalization undoes, so each copy and the head move as before. "per-head" trains every output copy at 1/S of
# its group's rate with S times the weight decay (AdamW's decay is lr x weight decay), so the copies' sum takes the
# original column's step and image NVS follows the image adapter's AdamW trajectory from the first step on (up to
# Adam's epsilon and a global gradient-norm clip, whose norm the copies change). "per-copy" is uv-kf32's rule.
WIDENED_OUT_RATES = ("per-head", "per-copy")


def widened_output_param_groups(groups, branches, frame_slots, *, lr, weight_decay):
    """Optimizer parameter groups with the ``"per-head"`` rule (see ``WIDENED_OUT_RATES``) for widened ``branches``.

    ``groups`` are torch parameter-group dicts (``params``, optionally ``lr`` and ``lr_scale``: the learning-rate
    schedule sets ``lr`` to its rate times ``lr_scale``); ``lr`` and ``weight_decay`` are the optimizer's defaults,
    which groups without their own take. Every group that holds branch output projections (``out_down``, or ``out`` of
    a full-rank branch) gives them up to a new group after the given ones, with ``lr`` and ``lr_scale`` divided and
    ``weight_decay`` multiplied by ``frame_slots``. The other groups keep their order and parameters.
    """
    if type(frame_slots) is not int or frame_slots < 2:
        raise ValueError("The per-head output rate is for branches widened into 2 or more frame slots")
    outputs = {id((branch.out_down if branch.rank else branch.out).weight) for branch in branches}
    if not outputs:
        raise ValueError("No camera branches to train at the per-head output rate")
    kept, moved, found = [], [], set()
    for group in groups:
        params = list(group["params"])
        own = [param for param in params if id(param) in outputs]
        found.update(id(param) for param in own)
        kept.append(dict(group, params=[param for param in params if id(param) not in outputs]))
        if own:
            moved.append(dict(group, params=own, lr=group.get("lr", lr) / frame_slots,
                              lr_scale=group.get("lr_scale", 1.) / frame_slots,
                              weight_decay=group.get("weight_decay", weight_decay) * frame_slots))
    if found != outputs:
        raise ValueError("Every camera branch output projection must be a trainable parameter of the optimizer")
    return [group for group in kept if group["params"]] + moved


# 10-06: PRoPE logit adapter. Every head of the pretrained self-attention gets PROPE_LOGIT_DIM extra query/key channels
# from a low-rank projection of the block's attention input, transformed by PRoPE (queries P_i^T, keys P_j^-1) on the
# visual rows, so its logit gains (P_i^T q').(P_j^-1 k') = q'^T P_i P_j^-1 k', a term of the two cameras' relative
# transform only (no origin). The query side's output layer starts at zero (the pretrained attention exactly); values
# and outputs are unchanged, so the cameras steer where each head looks while the content it copies stays its own.
PROPE_LOGIT_DIM = 64


class PropeLogitAdapter(nn.Module):
    """See PROPE_LOGIT_DIM. Bounded (10-06, the unbounded version's logits grew and training broke down after ~300
    steps): both sides are RMS-normalized per head before PRoPE, and the query side is scaled by tanh(theta_h), theta
    zero-initialized, so the extra logit of a head is at most about dim * |tanh| / sqrt(head_dim)."""

    def __init__(self, hidden_size, heads, rank, dim=PROPE_LOGIT_DIM, *, seed, device=None, dtype=None):
        super().__init__()
        if dim % 4 or dim < 4 or rank < 1:
            raise ValueError("PRoPE logit channels must be a positive multiple of 4, with a positive rank")
        self.heads, self.rank, self.dim = heads, rank, dim
        self.down = nn.utils.skip_init(nn.Linear, hidden_size, 2 * rank, bias=False, device=device, dtype=dtype)
        self.q_up = nn.utils.skip_init(nn.Linear, rank, heads * dim, bias=False, device=device, dtype=dtype)
        self.k_up = nn.utils.skip_init(nn.Linear, rank, heads * dim, bias=False, device=device, dtype=dtype)
        self.theta = nn.Parameter(torch.zeros(heads, device=device, dtype=dtype))
        generator = torch.Generator().manual_seed(10_000 + seed)
        with torch.no_grad():
            self.down.weight.copy_(torch.randn(2 * rank, hidden_size, generator=generator) * hidden_size ** -0.5)
            self.k_up.weight.copy_(torch.randn(heads * dim, rank, generator=generator) * rank ** -0.5)
            self.q_up.weight.copy_(torch.randn(heads * dim, rank, generator=generator) * rank ** -0.5)

    def forward(self, x, branch):
        """Extra query and key channels [rows, heads, dim] (zero outside the visual rows)."""
        rows = x.index_select(0, branch["index"]) if branch["span"] is None else x.narrow(0, *branch["span"])
        count = rows.shape[0]
        dtype = self.down.weight.dtype
        a, b = self.down(rows.to(dtype)).chunk(2, dim=-1)
        q = self.q_up(a).view(count, self.heads, self.dim)
        k = self.k_up(b).view(count, self.heads, self.dim)
        q = torch.nn.functional.rms_norm(q, (self.dim,), eps=1e-6) * torch.tanh(self.theta).view(1, -1, 1)
        k = torch.nn.functional.rms_norm(k, (self.dim,), eps=1e-6)
        local, span = branch["local"], (0, count)
        q = apply_camera_prope(q, branch["query"], local, 0, span).to(x.dtype)
        k = apply_camera_prope(k, branch["key_value"], local, 0, span).to(x.dtype)
        full_q = x.new_zeros(x.shape[0], self.heads, self.dim).index_copy(0, branch["index"], q)
        full_k = x.new_zeros(x.shape[0], self.heads, self.dim).index_copy(0, branch["index"], k)
        return full_q, full_k


def prope_logit_spec(rank, dim=PROPE_LOGIT_DIM):
    return dict(kind="prope_logit_adapter", rank=rank, dim=dim, rows="visual", q_init="tanh_gate_zero", qk_norm="rms")


def enable_prope_logit(dit, rank, *, dim=PROPE_LOGIT_DIM, device=None, dtype=None):
    existing = getattr(dit.blocks[0].attn, "prope_logit", None)
    created = existing is None or (existing.rank, existing.dim) != (rank, dim)
    if created:
        parameter = next(dit.parameters())
        device, dtype = device or parameter.device, dtype or parameter.dtype
        for index, block in enumerate(dit.blocks):
            block.attn.prope_logit = PropeLogitAdapter(dit.hidden_size, block.attn.num_heads, rank, dim, seed=index,
                                                       device=device, dtype=dtype)
    return [block.attn.prope_logit for block in dit.blocks], created


def disable_prope_logit(dit):
    for block in dit.blocks:
        if hasattr(block.attn, "prope_logit"):
            del block.attn.prope_logit
