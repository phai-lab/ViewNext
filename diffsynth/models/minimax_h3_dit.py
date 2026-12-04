from __future__ import annotations

import math

import os
import torch
import torch.nn as nn

from ..core.attention import attention_forward
from ..core.attention import attention as _attention_backend
from ..core.gradient import gradient_checkpoint_forward

try:
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except Exception:  # noqa: BLE001 - flash-attn is optional
    _flash_attn_varlen_func = None

MINIMAX_H3_ADALN_MODALITY_NUM = 3
_PATCH_T, _PATCH_H, _PATCH_W = 1, 2, 2


def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    # [1,24,T,H,W] -> [T*(H/2)*(W/2), 96]
    b, c, ft, fh, fw = (int(x) for x in latent.shape)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = latent.reshape(b, c, t, _PATCH_T, h, _PATCH_H, w, _PATCH_W)
    packed = torch.einsum("nctrhpwq->nthwcrpq", packed)
    return packed.reshape(b * t * h * w, c * _PATCH_T * _PATCH_H * _PATCH_W).contiguous()


def unpatchify_video(rows: torch.Tensor, ft: int, fh: int, fw: int, channel: int = 24) -> torch.Tensor:
    # [T*(H/2)*(W/2), 96] -> [1,24,T,H,W]  (inverse of patchify_video; ft/fh/fw match its input)
    t, h, w = ft // _PATCH_T, fh // _PATCH_H, fw // _PATCH_W
    packed = rows.reshape(-1, t, h, w, channel, _PATCH_T, _PATCH_H, _PATCH_W)
    latent = torch.einsum("nthwcrpq->nctrhpwq", packed)
    return latent.reshape(-1, channel, ft, fh, fw).contiguous()


def pack_audio(latent: torch.Tensor) -> torch.Tensor:
    # [audio_channel, 32, T] -> [audio_channel*T, 32]  (channel-major)
    ac, ld, steps = (int(x) for x in latent.shape)
    return latent.permute(0, 2, 1).reshape(ac * steps, ld).contiguous()


def unpack_audio(rows: torch.Tensor, audio_channel: int, steps: int, latent_dim: int = 32) -> torch.Tensor:
    # [audio_channel*T, 32] -> [audio_channel, 32, T]
    return rows.reshape(audio_channel, steps, latent_dim).permute(0, 2, 1).contiguous()


def _norm(size: int, *, eps: float) -> nn.RMSNorm:
    return nn.RMSNorm(size, eps=eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    rot_dim = freqs.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    cos = torch.cos(freqs).to(x.dtype).unsqueeze(1)
    sin = torch.sin(freqs).to(x.dtype).unsqueeze(1)
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


def _apply_view_rope(x: torch.Tensor, view_rope: dict) -> torch.Tensor:
    # The view axis rotates the head channels past native RoPE (see diffsynth.nvs.camera_tokens).
    start = view_rope["start"]
    return torch.cat((x[..., :start], _apply_rope(x[..., start:], view_rope["freqs"])), dim=-1)


def _modulate_scale_shift(x, shift, scale, indices):
    # Cast back to x: index_select on the AdaLN params can promote the expression.
    return (x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype)


def _modulate_dense(x, modulated, shift, scale):
    """Add per-row shift/scale offsets to an AdaLN modulation; zero offsets return ``modulated`` exactly."""
    return (modulated + (x * scale + shift)).to(x.dtype)


def _modulate_gate(x, gate, other, indices):
    return (x + gate.index_select(0, indices) * other).to(x.dtype)


def _modulate_gate_dense(x, gated, gate, other):
    """Add a per-row gate offset to a gated residual; a zero offset returns ``gated`` exactly."""
    return (gated + gate * other).to(x.dtype)


_flash_varlen_override = None


def set_flash_varlen_attention(function):
    """Use ``function`` (flash_attn 2's varlen call signature) for every varlen call; None restores the default.

    It replaces FlashAttention 2 whatever the attention backend setting, e.g. with another flash-attention build.
    """
    global _flash_varlen_override
    _flash_varlen_override = function


# Opt-in (DIFFSYNTH_FLASH_AUTOCAST=1): under --bf16-autocast the RMS-normed, RoPE'd queries and keys are float32,
# so _use_flash_varlen refused them and every training call fell back to the per-segment SDPA loop (whose SDPA casts to
# the autocast type). With the switch, float32 q/k/v under CUDA autocast take the fused varlen call too: cast to the
# autocast type first and returned as float32, as the loop does. Off by default: the default path is unchanged.
_FLASH_AUTOCAST = os.environ.get("DIFFSYNTH_FLASH_AUTOCAST") == "1"


def _flash_autocast(q):
    return _FLASH_AUTOCAST and q.dtype == torch.float32 and torch.is_autocast_enabled("cuda")


def _use_flash_varlen(q):
    """One fused varlen call for CUDA half inputs: the override, else flash_attn 2 on the flash_attention_2 backend."""
    return (
        (_flash_varlen_override is not None or (
            _flash_attn_varlen_func is not None
            and _attention_backend.ATTENTION_IMPLEMENTATION == "flash_attention_2"))
        and q.is_cuda
        and (q.dtype in (torch.float16, torch.bfloat16) or _flash_autocast(q))
    )


def _flash_inputs(q, k, v):
    """q/k/v for the fused varlen call and the dtype to return (float32 under autocast: _flash_autocast)."""
    if q.dtype == torch.float32:
        half = torch.get_autocast_dtype("cuda")
        return (q.to(half), k.to(half), v.to(half)), torch.float32
    return (q, k, v), q.dtype


# Packed multi-scene calls under --compile-blocks run eagerly. Traced, the code resumed after the
# cu_seqlens.tolist() graph break specialized on v's dtype and strides and on the Python segment bounds (empty tail,
# length % 8), which change from batch to batch, so it retraced every few steps (1-7 s each, about a third of all
# steps at 4 scenes per card). Its work is one SDPA call per segment, the same kernel eager or compiled.
@torch._dynamo.disable
def _looped_varlen_attention(q, k, v, cu_seqlens, softmax_scale):
    """Segment-by-segment attention through attention_forward (any backend; used for the torch/math path)."""
    out = torch.empty_like(q)
    bounds = cu_seqlens.tolist()
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop == start:
            continue
        seg_q = q[start:stop].transpose(0, 1).unsqueeze(0)
        seg_k = k[start:stop].transpose(0, 1).unsqueeze(0)
        seg_v = v[start:stop].transpose(0, 1).unsqueeze(0)
        seg_out = attention_forward(seg_q, seg_k, seg_v, scale=softmax_scale)
        out[start:stop] = seg_out.squeeze(0).transpose(0, 1)
    return out


_SINGLE_SEQUENCE_ATTENTION = "flash"
_SINGLE_SEQUENCE_ATTEND = None   # 10-27: the "sdpa" kernel's attention call, (q, k, v, scale) -> out, or SDPA


def set_single_sequence_attention(kernel, attend=None):
    """Kernel for calls holding one whole sequence: ``"flash"`` (default) or ``"cudnn"``.

    cuDNN fused attention ran forward+backward 1.75x faster than FlashAttention 2 for
    H3's 56 heads of 128 at 2.6k-4.2k tokens on one GPU; outputs differ at BF16
    rounding. A single scene may carry an alignment tail after its sequence
    (``cu_seqlens`` of three entries, ``max_seqlen`` the scene length); it attends to
    itself as in the varlen kernel. Packed multi-scene calls keep FlashAttention.
    ``"sdpa"``: the scene through PyTorch's flash / memory-efficient SDPA kernels; its alignment tail passes its values through (scene rows unchanged; one compiled variant for
    every tail length). Bounds are Python ints, so compiled blocks trace them without the per-segment
    loop's host sync, graph breaks and recompiles. ``attend`` (q, k, v,
    scale) -> out on ``[1, heads, tokens, head_dim]`` replaces the SDPA call.
    """
    global _SINGLE_SEQUENCE_ATTENTION, _SINGLE_SEQUENCE_ATTEND
    if kernel not in ("flash", "cudnn", "sdpa"):
        raise ValueError("Single-sequence attention must be 'flash', 'cudnn' or 'sdpa'")
    _SINGLE_SEQUENCE_ATTENTION = kernel
    _SINGLE_SEQUENCE_ATTEND = attend if kernel == "sdpa" else None


# Longest alignment pad a packed call can end with (run.py --sequence-alignment is 16 or 64); a scene is far longer.
MAX_ALIGNMENT_TAIL = 64


def single_sequence_with_tail(entries, total, max_seqlen):
    """Whether a call is one scene (``max_seqlen`` rows) plus at most an alignment tail, from Python ints only.

    The single-sequence fast path once tested ``cu_seqlens`` entries alone (<= 3), which a pack of two scenes also has
    ([0, a, a + b]); it then attended rows [:max_seqlen] as one sequence (the shorter scene leaking into the longer's
    attention) and passed the other scene's remaining rows through as if they were padding. A real tail is shorter than
    the largest alignment; any second scene is not."""
    return entries <= 3 and max_seqlen is not None and 0 <= total - max_seqlen < MAX_ALIGNMENT_TAIL


def _sdpa_varlen_attention(q, k, v, cu_seqlens, softmax_scale, max_seqlen=None):
    """Full attention within each segment of ``cu_seqlens``; q/k/v are [total_tokens, heads, head_dim].

    On the flash_attention_2 backend this is a single flash_attn_varlen call: no per-segment loop, no
    host sync on ``cu_seqlens`` and no layout copies. Other backends (including
    ``DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch`` for deterministic checks) run the segments one by one.
    """
    # "sdpa": float32 q/k/v under autocast too (the RMS-normed, RoPE'd queries and keys can come out float32 under
    # --bf16-autocast). The loop's SDPA casts them to the autocast type; so does this
    # path, and it returns float32.
    autocast_cast = (_SINGLE_SEQUENCE_ATTENTION == "sdpa" and q.dtype == torch.float32
                     and torch.is_autocast_enabled("cuda"))
    if (_SINGLE_SEQUENCE_ATTENTION == "sdpa" and single_sequence_with_tail(cu_seqlens.numel(), q.shape[0], max_seqlen)
            and q.is_cuda and (q.dtype in (torch.float16, torch.bfloat16) or autocast_cast)):
        # 10-27: no branch on the alignment tail. The scene's rows attend as before; the tail rows (the
        # packing's alignment pad: no camera rows, no loss, a segment of their own) pass their values through instead
        # of attending among themselves, which leaves every scene row's output and gradient unchanged. The branches
        # (a tail of 0, 1 or more rows; cu_seqlens of 2 or 3 entries) were variants of every compiled block: a rank
        # meeting a rare scene length (an empty or one-row tail) retraced it for 40-50 s while the others waited, still
        # every few steps past step 40. ("<= 3" rather than "in (2, 3)": the same calls, without a guard on which.)
        dtype = q.dtype
        if autocast_cast:
            q, k, v = (x.to(torch.get_autocast_dtype("cuda")) for x in (q, k, v))
        segment = [x[:max_seqlen].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
        if _SINGLE_SEQUENCE_ATTEND is not None:
            out = _SINGLE_SEQUENCE_ATTEND(*segment, softmax_scale)
        else:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                out = torch.nn.functional.scaled_dot_product_attention(*segment, scale=softmax_scale)
        # slice_scatter rather than cat with v[max_seqlen:]: no tensor of the tail's size, whose 0 / 1 rows
        # AOTAutograd's functionalization and contiguity checks still specialized on (one variant each).
        return torch.slice_scatter(v, out.squeeze(0).transpose(0, 1), 0, 0, max_seqlen).to(dtype)
    if (_SINGLE_SEQUENCE_ATTENTION == "cudnn" and cu_seqlens.numel() in (2, 3) and max_seqlen is not None
            and q.is_cuda and (q.dtype in (torch.float16, torch.bfloat16) or autocast_cast)):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        dtype = q.dtype
        if autocast_cast:
            q, k, v = (x.to(torch.get_autocast_dtype("cuda")) for x in (q, k, v))
        outputs = []
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION if _SINGLE_SEQUENCE_ATTENTION == "cudnn"
                         else [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            for start, stop in ((0, max_seqlen), (max_seqlen, q.shape[0])):
                if stop - start == 1:
                    # cuDNN rejects length 1; one token attends only to itself.
                    outputs.append(v[start:stop])
                elif stop > start:
                    segment = [x[start:stop].transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
                    out = (_SINGLE_SEQUENCE_ATTEND(*segment, softmax_scale) if _SINGLE_SEQUENCE_ATTEND is not None
                           else torch.nn.functional.scaled_dot_product_attention(*segment, scale=softmax_scale))
                    outputs.append(out.squeeze(0).transpose(0, 1))
        return (torch.cat(outputs) if len(outputs) > 1 else outputs[0]).to(dtype)
    if _use_flash_varlen(q):
        if max_seqlen is None:
            max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max())
        cu = cu_seqlens if cu_seqlens.dtype == torch.int32 else cu_seqlens.to(torch.int32)
        varlen = _flash_varlen_override or _flash_attn_varlen_func
        (q, k, v), dtype = _flash_inputs(q, k, v)
        return varlen(q, k, v, cu, cu, int(max_seqlen), int(max_seqlen), softmax_scale=softmax_scale).to(dtype)
    return _looped_varlen_attention(q, k, v, cu_seqlens, softmax_scale)


def _looped_varlen_attention_qk(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale):
    """``_looped_varlen_attention`` with separate query and key/value segments (the torch/math path)."""
    out = q.new_zeros(q.shape[0], q.shape[1], v.shape[-1])
    for (start, stop), (key_start, key_stop) in zip(zip(cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist()),
                                                    zip(cu_seqlens_k[:-1].tolist(), cu_seqlens_k[1:].tolist())):
        if stop == start:
            continue
        if key_stop == key_start:
            raise ValueError("Every query segment needs keys")
        seg_q = q[start:stop].transpose(0, 1).unsqueeze(0)
        seg_k = k[key_start:key_stop].transpose(0, 1).unsqueeze(0)
        seg_v = v[key_start:key_stop].transpose(0, 1).unsqueeze(0)
        seg_out = attention_forward(seg_q, seg_k, seg_v, scale=softmax_scale)
        out[start:stop] = seg_out.squeeze(0).transpose(0, 1)
    return out


def _sdpa_varlen_attention_qk(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale, max_seqlen_q=None, max_seqlen_k=None):
    """Full attention of query segment ``i`` (rows ``cu_seqlens_q[i]:cu_seqlens_q[i + 1]`` of q, ``[total_q, heads,
    head_dim]``) to key/value segment ``i`` (rows of ``cu_seqlens_k`` in k and v, ``[total_k, heads, head_dim]``).

    The camera branch's cross-phase keys (10-24, ``diffsynth.nvs.camera_branch``): every scene's rows attend to S
    copies of them. The backends of ``_sdpa_varlen_attention`` (which is unchanged): one flash varlen call with the
    query and key bounds (a kernel set through ``set_flash_varlen_attention``, else FlashAttention 2), or the
    segments one by one (``DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch``). The cuDNN single-sequence kernel is not used.
    """
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Query and key segments must come in pairs")
    if _use_flash_varlen(q):
        if max_seqlen_q is None:
            max_seqlen_q = int((cu_seqlens_q[1:] - cu_seqlens_q[:-1]).max())
        if max_seqlen_k is None:
            max_seqlen_k = int((cu_seqlens_k[1:] - cu_seqlens_k[:-1]).max())
        cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
        cu_k = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)
        varlen = _flash_varlen_override or _flash_attn_varlen_func
        (q, k, v), dtype = _flash_inputs(q, k, v)
        return varlen(q, k, v, cu_q, cu_k, int(max_seqlen_q), int(max_seqlen_k), softmax_scale=softmax_scale).to(dtype)
    return _looped_varlen_attention_qk(q, k, v, cu_seqlens_q, cu_seqlens_k, softmax_scale)


class MiniMaxH3Rope(nn.Module):
    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.inv_freq_len = inv_freq_len
        self.inv_freq = nn.Parameter(self._build_inv_freq())

    def _build_inv_freq(self, device=None) -> torch.Tensor:
        steps = torch.arange(0, self.inv_freq_len, dtype=torch.float32, device=device)
        return 1.0 / (10000.0 ** (steps / self.inv_freq_len))

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(f"img_position_ids must be [1, S, 3], got {list(img_position_ids.shape)}")
        pos = img_position_ids[0].to(torch.float32)
        inv_freq = self._build_inv_freq(pos.device)
        per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(self, timestep_input_dim, time_embed_hidden_size, time_embed_dim):
        super().__init__()
        self.frequency_embedding_size = timestep_input_dim
        self.proj_in = nn.Linear(timestep_input_dim, time_embed_hidden_size, bias=True)
        self.proj_out = nn.Linear(time_embed_hidden_size, time_embed_dim, bias=True)

    def forward(self, t: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        half = self.frequency_embedding_size // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        )
        args = t.to(torch.float32)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden = self.proj_in(t_freq.to(dtype))
        hidden = nn.functional.silu(hidden)
        return self.proj_out(hidden)


class MiniMaxH3Attention(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps):
        super().__init__()
        self.num_heads = num_attention_heads
        self.head_dim = attention_head_dim
        inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.qkv_proj = nn.Linear(hidden_size, inner_dim * 3, bias=False)
        self.q_norm = _norm(attention_head_dim, eps=qk_norm_eps)
        self.k_norm = _norm(attention_head_dim, eps=qk_norm_eps)
        self.out_proj = nn.Linear(inner_dim, hidden_size, bias=False)

    def forward(self, x, *, rope_freqs, cu_seqlens, max_seqlen=None, camera_prope=None, view_rope=None,
                prope_logit=None):
        total = x.shape[0]
        qkv = self.qkv_proj(x)
        qkv = qkv.view(total, self.num_heads, 3, self.head_dim)
        q = qkv[:, :, 0, :]
        k = qkv[:, :, 1, :]
        v = qkv[:, :, 2, :]
        q = self.q_norm(q)
        k = self.k_norm(k)
        if rope_freqs is not None:
            q = _apply_rope(q, rope_freqs)
            k = _apply_rope(k, rope_freqs)
        if view_rope is not None:
            q = _apply_view_rope(q, view_rope)
            k = _apply_view_rope(k, view_rope)
        if prope_logit is not None and hasattr(self, "prope_logit"):
            # 10-06 PRoPE logit adapter (diffsynth.nvs.camera_branch): extra relative-camera query/key channels.
            extra_q, extra_k = self.prope_logit(x, prope_logit)
            width = 192 if self.head_dim + extra_q.shape[-1] <= 192 else 256
            pad = q.new_zeros(total, self.num_heads, width - self.head_dim - extra_q.shape[-1])
            q_aug = torch.cat((q, extra_q, pad), dim=-1)
            k_aug = torch.cat((k, extra_k, pad), dim=-1)
            v_aug = torch.cat((v, q.new_zeros(total, self.num_heads, width - self.head_dim)), dim=-1)
            out = _sdpa_varlen_attention(q_aug, k_aug, v_aug, cu_seqlens=cu_seqlens, softmax_scale=self.softmax_scale,
                                         max_seqlen=max_seqlen)[..., :self.head_dim]
            return self.out_proj(out.reshape(total, self.num_heads * self.head_dim))
        gate = getattr(self, "prope_gate", None) if camera_prope is not None else None
        if gate is not None:
            return self.out_proj(self._gated_prope_attention(q, k, v, camera_prope, gate, cu_seqlens, max_seqlen)
                                 .reshape(total, self.num_heads * self.head_dim))
        if camera_prope is not None:
            # Native RoPE owns the leading channels; camera PRoPE only the rest.
            from ..nvs.prope import apply_camera_prope
            index, start, span = camera_prope["index"], camera_prope["start"], camera_prope.get("span")
            q = apply_camera_prope(q, camera_prope["query"], index, start, span)
            k = apply_camera_prope(k, camera_prope["key_value"], index, start, span)
            v = apply_camera_prope(v, camera_prope["key_value"], index, start, span)
        out = _sdpa_varlen_attention(q, k, v, cu_seqlens=cu_seqlens, softmax_scale=self.softmax_scale,
                                     max_seqlen=max_seqlen)
        if camera_prope is not None:
            out = apply_camera_prope(out, camera_prope["output"], index, start, span)
        out = out.reshape(total, self.num_heads * self.head_dim)
        return self.out_proj(out)


    def _gated_prope_attention(self, q, k, v, camera_prope, gate, cu_seqlens, max_seqlen):
        """The "prope-gated" encoding (10-06): camera PRoPE added to the pretrained attention without replacing it.

        Each head keeps its channels and gets a copy of the camera channels ``c = [start:]`` in PRoPE form, so the
        logit of camera rows i, j is ``q_r.k_r + (1 - g) q_c.k_c + g (P_i^T q_c).(P_j^-1 k_c)`` and the camera
        channels' output ``(1 - g) o_c + g P_i o'`` (``o'`` from the values ``P_j^-1 v_c``), with ``g`` the head's
        zero-initialized gate: at ``g = 0`` this is the pretrained attention exactly, and every term only depends on
        relative cameras. Rows without a camera (text) keep their channels and contribute nothing to the PRoPE copy.
        The head is padded to 192 channels for the attention kernels; the softmax scale stays the original.
        """
        from ..nvs.prope import apply_camera_prope
        index, start, span = camera_prope["index"], camera_prope["start"], camera_prope.get("span")
        total, heads, dim = q.shape
        g = gate.to(q.dtype).view(1, heads, 1)
        camera = q.new_zeros(total, 1, 1).index_fill(0, index, 1)
        moved_q = apply_camera_prope(q, camera_prope["query"], index, start, span)[..., start:]
        moved_k = apply_camera_prope(k, camera_prope["key_value"], index, start, span)[..., start:]
        moved_v = apply_camera_prope(v, camera_prope["key_value"], index, start, span)[..., start:]
        pad = q.new_zeros(total, heads, 192 - dim - (dim - start))
        q_aug = torch.cat((q[..., :start], q[..., start:] * (1 - g * camera), moved_q * (g * camera), pad), dim=-1)
        k_aug = torch.cat((k, moved_k * camera, pad), dim=-1)
        v_aug = torch.cat((v, moved_v * camera, pad), dim=-1)
        out = _sdpa_varlen_attention(q_aug, k_aug, v_aug, cu_seqlens=cu_seqlens, softmax_scale=self.softmax_scale,
                                     max_seqlen=max_seqlen)
        relative = apply_camera_prope(torch.cat((out[..., :start], out[..., dim:2 * dim - start]), dim=-1),
                                      camera_prope["output"], index, start, span)[..., start:]
        mixed = out[..., start:dim] + (g * camera) * (relative - out[..., start:dim])
        return torch.cat((out[..., :start], mixed), dim=-1)


class MiniMaxH3MLP(nn.Module):
    def __init__(self, hidden_size, ffn_hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_hidden_size * 2, bias=False)
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def forward(self, x):
        hidden = self.fc1(x)
        gate, up = hidden.chunk(2, dim=-1)
        hidden = nn.functional.silu(gate) * up
        return self.fc2(hidden)


class MiniMaxH3AdalnProj(nn.Module):
    def __init__(self, hidden_size, time_embed_dim, out_features, *, expand_ratio, modality_num):
        super().__init__()
        if out_features != expand_ratio * hidden_size * modality_num:
            raise ValueError(
                f"adaln out_features mismatch: {out_features} != {expand_ratio}*{hidden_size}*{modality_num}"
            )
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = hidden_size
        self.linear = nn.Linear(time_embed_dim, out_features, bias=True)

    def forward(self, t_emb):
        x = nn.functional.silu(t_emb)
        x = self.linear(x)
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps):
        super().__init__()
        self.norm1 = _norm(hidden_size, eps=norm_eps)
        self.norm2 = _norm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_hidden_size)

    def forward(self, x, *, cu_seqlens, max_seqlen):
        x = x + self.attn(self.norm1(x), rope_freqs=None, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps, final_norm_eps):
        super().__init__()
        self.blocks = nn.ModuleList(
            [MiniMaxH3TokenRefinerBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps) for _ in range(num_layers)]
        )
        self.final_norm = _norm(hidden_size, eps=final_norm_eps)

    def forward(self, x, *, cu_seqlens, max_seqlen):
        for block in self.blocks:
            x = block(x, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        return self.final_norm(x)


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, time_embed_dim, adaln_out_features, norm_eps, qk_norm_eps):
        super().__init__()
        self.norm1 = _norm(hidden_size, eps=norm_eps)
        self.norm2 = _norm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(hidden_size, num_attention_heads, attention_head_dim, qk_norm_eps)
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_hidden_size)
        self.adaln_proj = MiniMaxH3AdalnProj(hidden_size, time_embed_dim, adaln_out_features, expand_ratio=6, modality_num=MINIMAX_H3_ADALN_MODALITY_NUM)

    def forward(self, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen, camera_prope=None,
                view_rope=None, camera_rows=None, camera_branch=None, native=None):
        if native is not None:
            if native.get("mode") == "attention":
                return self.forward_attention_only(x, t_emb=t_emb, combined_indices=combined_indices,
                                                   rope_freqs=rope_freqs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                                                   camera_branch=camera_branch, native=native)
            return self.forward_branch_only(x, t_emb=t_emb, combined_indices=combined_indices,
                                            camera_branch=camera_branch, native=native)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        # Camera AdaLN (diffsynth.nvs.camera_adaln): per-row shift/scale offsets from each row's camera rays,
        # and with six outputs per channel also gate offsets (H3's term order).
        dense = None
        if camera_rows is not None:
            offsets = self.camera_adaln(camera_rows)
            parts = offsets.chunk(offsets.shape[-1] // shift_msa.shape[-1], dim=-1)
            dense = dict(zip(("shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp")
                             if len(parts) == 6 else ("shift_msa", "scale_msa", "shift_mlp", "scale_mlp"), parts))
        residual = x
        h = self.norm1(x)
        modulated = _modulate_scale_shift(h, shift_msa, scale_msa, combined_indices)
        h = modulated if dense is None else _modulate_dense(h, modulated, dense["shift_msa"], dense["scale_msa"])
        # Only pass the keywords when used: Comfy attention forwards do not accept them.
        camera = {key: value for key, value in (("camera_prope", camera_prope), ("view_rope", view_rope))
                  if value is not None}
        attn_in = h
        if camera_branch is not None and hasattr(self.attn, "prope_logit"):
            camera["prope_logit"] = camera_branch
        h = self.attn(h, rope_freqs=rope_freqs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, **camera)
        if camera_branch is not None:
            # Relative-camera attention next to the self-attention (diffsynth.nvs.camera_branch), under its gate.
            h = h + self.camera_branch(attn_in, camera_branch)
        x = _modulate_gate(residual, gate_msa, h, combined_indices)
        if dense is not None and "gate_msa" in dense:
            x = _modulate_gate_dense(residual, x, dense["gate_msa"], h)
        residual = x
        h = self.norm2(x)
        modulated = _modulate_scale_shift(h, shift_mlp, scale_mlp, combined_indices)
        h = modulated if dense is None else _modulate_dense(h, modulated, dense["shift_mlp"], dense["scale_mlp"])
        h = self.mlp(h)
        out = _modulate_gate(residual, gate_mlp, h, combined_indices)
        if dense is not None and "gate_mlp" in dense:
            out = _modulate_gate_dense(residual, out, dense["gate_mlp"], h)
        return out

    def forward_branch_only(self, x, *, t_emb, combined_indices, camera_branch, native):
        """10-25 branch-only late frame queries (diffsynth.nvs.frame_query_tokens): the self-attention and the MLP
        run on the native rows (the first ``native["used"]`` rows, with the native sequence's RoPE, AdaLN indices and
        bounds) and the camera branch on every row, so the query rows keep residual streams of their own that only the
        camera branch updates (gated as the attention output), and the native rows meet them only in the branch."""
        if camera_branch is None:
            raise ValueError("Branch-only frame queries need the camera branch")
        squeeze = x.ndim == 3
        flat = x[0] if squeeze else x
        used = native["used"]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        attn_in = _modulate_scale_shift(self.norm1(flat), shift_msa, scale_msa, combined_indices)
        h_native = self.attn(attn_in[:used], rope_freqs=native["rope_freqs"], cu_seqlens=native["cu_seqlens"],
                             max_seqlen=native["max_seqlen"])
        h = self.camera_branch(attn_in, camera_branch)
        h = torch.cat((h[:used] + h_native, h[used:]))
        flat = _modulate_gate(flat, gate_msa, h, combined_indices)
        rows = flat[:used]
        mlp_in = _modulate_scale_shift(self.norm2(rows), shift_mlp, scale_mlp, native["combined_indices"])
        rows = _modulate_gate(rows, gate_mlp, self.mlp(mlp_in), native["combined_indices"])
        out = torch.cat((rows, flat[used:]))
        return out[None] if squeeze else out


    def forward_attention_only(self, x, *, t_emb, combined_indices, rope_freqs, cu_seqlens, max_seqlen, camera_branch,
                               native):
        """10-25 attention-only frame queries: every row takes part in the self-attention and the camera branch (the
        extended sequence), and only the native rows (the first ``native["used"]``) go through the MLP, so the query
        rows keep residual streams that the attention and the branch update without the MLP's cost."""
        squeeze = x.ndim == 3
        flat = x[0] if squeeze else x
        used = native["used"]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        attn_in = _modulate_scale_shift(self.norm1(flat), shift_msa, scale_msa, combined_indices)
        h = self.attn(attn_in, rope_freqs=rope_freqs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        if camera_branch is not None:
            h = h + self.camera_branch(attn_in, camera_branch)
        flat = _modulate_gate(flat, gate_msa, h, combined_indices)
        rows = flat[:used]
        mlp_in = _modulate_scale_shift(self.norm2(rows), shift_mlp, scale_mlp, native["combined_indices"])
        rows = _modulate_gate(rows, gate_mlp, self.mlp(mlp_in), native["combined_indices"])
        out = torch.cat((rows, flat[used:]))
        return out[None] if squeeze else out


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(self, hidden_size, time_embed_dim, final_adaln_out_features, latents_dim, audio_latents_dim, patch_size, final_norm_eps):
        super().__init__()
        video_patch_dim = latents_dim * patch_size[0] * patch_size[1] * patch_size[2]
        self.norm = _norm(hidden_size, eps=final_norm_eps)
        self.adaln_proj = MiniMaxH3AdalnProj(hidden_size, time_embed_dim, final_adaln_out_features, expand_ratio=2, modality_num=1)
        self.video_out = nn.Linear(hidden_size, video_patch_dim, bias=True)
        self.audio_out = nn.Linear(hidden_size, audio_latents_dim, bias=True)

    def forward(self, x, *, t_emb, inverse_indices, return_hidden=False):
        shift, scale = self.adaln_proj(t_emb)
        h = self.norm(x)
        h = _modulate_scale_shift(h, shift, scale, inverse_indices)
        video = self.video_out(h)
        audio = self.audio_out(h)
        # 10-25: the modulated rows also feed the phase readout (diffsynth.nvs.phase_readout).
        return (video, audio, h) if return_hidden else (video, audio)


class MiniMaxH3DiT(nn.Module):
    _repeated_blocks = ["MiniMaxH3DiTBlock"]

    def __init__(
        self,
        num_layers: int = 50,
        token_refiner_num_layers: int = 2,
        hidden_size: int = 5376,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_hidden_size: int = 14336,
        latents_dim: int = 24,
        audio_latents_dim: int = 32,
        patch_size: tuple = (1, 2, 2),
        text_dim: int = 5120,
        timestep_input_dim: int = 256,
        time_embed_hidden_size: int = 5376,
        time_embed_dim: int = 2688,
        adaln_out_features: int = 96768,
        final_adaln_out_features: int = 10752,
        rope_inv_freq_len: int = 16,
        norm_eps: float = 1e-5,
        qk_norm_eps: float = 1e-5,
        final_norm_eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_channels_latents = latents_dim
        video_patch_dim = latents_dim * patch_size[0] * patch_size[1] * patch_size[2]

        self.video_patch_proj = nn.Linear(video_patch_dim, hidden_size, bias=True)
        self.audio_patch_proj = nn.Linear(audio_latents_dim, hidden_size, bias=True)
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True)
        self.time_embedder = MiniMaxH3TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim)
        self.rope = MiniMaxH3Rope(rope_inv_freq_len)
        self.token_refiner = MiniMaxH3TokenRefiner(
            token_refiner_num_layers, hidden_size, num_attention_heads, attention_head_dim,
            ffn_hidden_size, norm_eps, qk_norm_eps, final_norm_eps,
        )
        self.blocks = nn.ModuleList(
            [MiniMaxH3DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size, time_embed_dim, adaln_out_features, norm_eps, qk_norm_eps) for _ in range(num_layers)]
        )
        self.final_layer = MiniMaxH3FinalLayer(hidden_size, time_embed_dim, final_adaln_out_features, latents_dim, audio_latents_dim, patch_size, final_norm_eps)

    def _camera_prope(self, camera_prope, rope_dim, img_pos, device):
        """Validate token-aligned PRoPE transforms (see ``diffsynth.nvs.prope``)."""
        if "forward" in vars(self.blocks[0].attn):
            raise ValueError("Camera PRoPE requires the native H3 attention, not a Comfy layout")
        width = self.blocks[0].attn.head_dim - rope_dim
        if width <= 0 or width % 4:
            raise ValueError("Camera PRoPE needs head channels outside native RoPE, in multiples of 4")
        index = camera_prope["index"].to(device=device, dtype=torch.long).view(-1)
        matrices = {key: camera_prope[key].to(device=device, dtype=torch.float32)
                    for key in ("query", "key_value", "output")}
        if any(value.shape != (index.numel(), 4, 4) for value in matrices.values()):
            raise ValueError("Camera PRoPE transforms must be [visual rows, 4, 4]")
        if not torch.equal(index, img_pos.to(device)):
            raise ValueError("Camera PRoPE rows must be the packed visual rows, in order")
        # One scene's visual rows form one contiguous range: blocks slice it instead of gathering.
        first = int(index[0]) if index.numel() else 0
        contiguous = index.numel() > 0 and torch.equal(
            index, torch.arange(first, first + index.numel(), device=device, dtype=index.dtype))
        return dict(matrices, index=index, start=rope_dim, span=(first, index.numel()) if contiguous else None)

    def _view_rope(self, view_ids, rope_dim, seq_len, device):
        """RoPE angles of the view axis on the head channels past native RoPE (``diffsynth.nvs.camera_tokens``)."""
        if "forward" in vars(self.blocks[0].attn):
            raise ValueError("The view axis requires the native H3 attention, not a Comfy layout")
        width = self.blocks[0].attn.head_dim - rope_dim
        if width <= 0 or width % 2:
            raise ValueError("The view axis needs an even number of head channels outside native RoPE")
        ids = view_ids.to(device=device, dtype=torch.float32).view(-1)
        if ids.numel() != seq_len:
            raise ValueError("view_ids must give one view-axis id per packed row")
        half = width // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(half, device=device, dtype=torch.float32) / half))
        angles = ids[:, None] * inv_freq[None]
        return dict(freqs=torch.cat((angles, angles), dim=-1), start=rope_dim)

    def _embed(self, *, x, audio_x, text_embeddings_selected, unique_timesteps, img_pos, audio_pos, text_pos, refiner_cu_seqlens, refiner_max_seqlen, seq_len, device):
        dtype = text_embeddings_selected.dtype
        x_rows = x.view(-1, x.shape[-1]).index_select(0, img_pos).to(dtype)
        video_embed = self.video_patch_proj(x_rows)
        audio_rows = audio_x.view(-1, audio_x.shape[-1]).index_select(0, audio_pos).to(dtype)
        audio_embed = self.audio_patch_proj(audio_rows)
        text_rows = text_embeddings_selected.to(device=device)
        text_embed = self.condition_proj(text_rows)
        text_embed = self.token_refiner(text_embed, cu_seqlens=refiner_cu_seqlens, max_seqlen=refiner_max_seqlen)

        embeddings = torch.zeros((seq_len, self.hidden_size), device=device, dtype=dtype)
        embeddings.index_add_(0, text_pos, text_embed.to(dtype)[: text_pos.shape[0]])
        embeddings.index_add_(0, img_pos, video_embed.to(dtype)[: img_pos.shape[0]])
        embeddings.index_add_(0, audio_pos, audio_embed.to(dtype)[: audio_pos.shape[0]])

        t_emb = self.time_embedder(unique_timesteps, dtype=dtype)
        return embeddings, t_emb

    def forward(
        self,
        x,
        audio_x,
        img_position_ids,
        unique_timesteps,
        inverse_indices,
        update_mask,
        token_tags,
        prompt_embeds,
        img_pos_info,
        audio_pos_info,
        text_pos_info,
        img_pos_for_infer_output_info,
        packed_seq_params,
        refiner_packed_seq_params,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        update_audio_mask=None,
        skip_mask_out_condition=False,
        control_hints=None,
        nvs_condition=None,
        camera_prope=None,
        camera_tokens=None,
        view_ids=None,
        camera_adaln=None,
        phase_readout_layout=None,
        late_queries=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inverse_indices = inverse_indices.view(-1).to(torch.long)
        token_tags = token_tags.view(-1).to(torch.long)
        text_selected = prompt_embeds

        img_pos = img_pos_info["position_ids"].view(-1).to(torch.long)
        audio_pos = audio_pos_info["position_ids"].view(-1).to(torch.long)
        text_pos = text_pos_info["position_ids"].view(-1).to(torch.long)
        infer_out_pos = img_pos_for_infer_output_info["position_ids"].view(-1).to(torch.long)

        cu_seqlens = packed_seq_params["cu_seqlens_q"].to(torch.int32)
        max_seqlen = int(packed_seq_params["max_seqlen_q"])
        if (_SINGLE_SEQUENCE_ATTENTION == "cudnn" and cu_seqlens.numel() == 3
                and int(cu_seqlens[1]) != max_seqlen):
            raise ValueError("cuDNN attention expects one sequence followed by an alignment tail")
        refiner_cu = refiner_packed_seq_params["cu_seqlens_q"].to(torch.int32)
        refiner_max = int(refiner_packed_seq_params["max_seqlen_q"])

        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
        seq_len = int(x.shape[1])
        device = x.device

        rope_freqs = self.rope(img_position_ids).to(device)

        decoder_input, t_emb = self._embed(
            x=x, audio_x=audio_x, text_embeddings_selected=text_selected,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos.to(device), audio_pos=audio_pos.to(device), text_pos=text_pos.to(device),
            refiner_cu_seqlens=refiner_cu.to(device), refiner_max_seqlen=refiner_max,
            seq_len=seq_len, device=device,
        )

        if nvs_condition is not None:
            if not hasattr(self, "nvs_condition_proj"):
                raise ValueError("Enable MiniMax-H3 NVS conditioning before passing nvs_condition")
            if nvs_condition.ndim != 2 or nvs_condition.shape[0] != img_pos.numel():
                raise ValueError("nvs_condition must provide one row per visual token")
            condition = nvs_condition.to(self.nvs_condition_proj.weight.dtype)
            base = self.nvs_condition_proj.in_features
            condition_embed = self.nvs_condition_proj(condition[:, :base])
            if condition.shape[1] != base:
                # Video group rays: extra columns through their own zero-initialized projection.
                extra = getattr(self, "video_ray_proj", None)
                if extra is None or condition.shape[1] != base + extra.in_features:
                    raise ValueError("nvs_condition has columns beyond the NVS projection without video_ray_proj")
                condition_embed = condition_embed + extra(condition[:, base:])
            decoder_input = decoder_input.index_add(0, img_pos.to(device), condition_embed.to(decoder_input))

        if camera_tokens is not None:
            encoder = getattr(self, "camera_token_mlp", None)
            if encoder is None:
                raise ValueError("Enable camera tokens before passing camera_tokens")
            index = camera_tokens["index"].to(device=device, dtype=torch.long).view(-1)
            features = camera_tokens["features"]
            if features.ndim != 2 or features.shape[0] != index.numel():
                raise ValueError("camera_tokens must provide one feature row per camera row")
            camera_embed = encoder(features.to(device=device, dtype=encoder.proj_in.weight.dtype))
            decoder_input = decoder_input.index_add(0, index, camera_embed.to(decoder_input))

        camera_branch = None
        branch_layer = getattr(self.blocks[0], "camera_branch", None)
        if branch_layer is not None and getattr(self, "camera_branch_off", False):
            # Camera guidance's free pass of the "prope-branch" encoding (10-06): the model without its branches.
            branch_layer, camera_prope = None, None
        if branch_layer is not None:
            # The "prope-branch" encoding: the PRoPE transforms feed every block's camera branch, not its attention.
            if camera_prope is None:
                raise ValueError("Camera branches need the PRoPE transforms of every visual row")
            if camera_prope.get("prepared"):
                # Built outside the DiT (model_fn_minimax_h3_nvs), whose whole-model compile cannot trace its checks.
                camera_branch = camera_prope
            else:
                from ..nvs.camera_branch import camera_branch_inputs
                # A video forward of a branch with time channels (10-24) passes its packing's img_frame_times as
                # camera_prope["frame_times"].
                camera_branch = camera_branch_inputs(camera_prope, img_pos, img_position_ids, cu_seqlens,
                                                     branch_layer.rope_dim, device, order=branch_layer.order,
                                                     frame_slots=branch_layer.frame_slots,
                                                     time_dims=branch_layer.time_dims,
                                                     frame_times=camera_prope.get("frame_times"))
            camera_prope = None
        if camera_prope is not None:
            if view_ids is not None:
                raise ValueError("Camera PRoPE and the view axis use the same head channels; pass one")
            camera_prope = self._camera_prope(camera_prope, rope_freqs.shape[-1], img_pos, device)
        view_rope = None if view_ids is None else self._view_rope(view_ids, rope_freqs.shape[-1], seq_len, device)
        camera_rows = None
        adaln = getattr(self.blocks[0], "camera_adaln", None)
        if (camera_adaln is None) != (adaln is None):
            raise ValueError("Camera AdaLN needs both its block layers and camera_adaln features")
        if camera_adaln is not None:
            # One feature row per visual row (diffsynth.nvs.camera_adaln); text and padding rows stay zero.
            if camera_adaln.ndim != 2 or camera_adaln.shape != (img_pos.numel(), adaln.in_features):
                raise ValueError("camera_adaln must provide one feature row per visual token")
            camera_rows = camera_adaln.new_zeros(seq_len, adaln.in_features, device=device,
                                                 dtype=next(adaln.parameters()).dtype)
            camera_rows.index_copy_(0, img_pos.to(device), camera_adaln.to(camera_rows))

        combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM + token_tags.clamp(min=0)).to(device)
        inverse_indices = inverse_indices.to(device)

        hidden = decoder_input
        cu_seqlens = cu_seqlens.to(device)
        checkpoint_every = getattr(self, "gradient_checkpointing_every", 1)
        if type(checkpoint_every) is not int or checkpoint_every < 1:
            raise ValueError("gradient_checkpointing_every must be a positive integer")
        # 10-27: the last ``gradient_checkpointing_keep`` blocks keep their activations instead of recomputing
        # them (same values; memory for speed within a budget, where checkpointing every other block overflowed)
        keep_from = len(self.blocks) - getattr(self, "gradient_checkpointing_keep", 0)
        readout = getattr(self, "phase_readout", None)
        readout_on = readout is not None and phase_readout_layout is not None and camera_branch is not None
        if readout is not None:   # the frame loss reads only this forward's per-frame predictions
            readout.frame_predictions = None
        tap_blocks = set(readout.tap_blocks) if readout_on else set()
        tap_rows = []
        if late_queries is not None and tap_blocks:
            raise ValueError("Late frame queries change the sequence length: no phase readout taps")
        if late_queries is not None and late_queries.get("end") and readout_on:
            raise ValueError("A phase readout reads the query rows after the last block: no frame query end block")
        native = before_queries = None
        for block_id, block in enumerate(self.blocks):
            if late_queries is not None and late_queries.get("end") and block_id == late_queries["end"]:
                # 10-25 night: the query rows end here; the native rows run the remaining blocks alone, exactly as
                # they ran the blocks before the start (sequence, RoPE, timesteps, segments, camera branch).
                flat = hidden[0] if hidden.ndim == 3 else hidden
                shrunk = flat.new_zeros(before_queries["seq_len"], flat.shape[-1])
                native_index = late_queries.get("native_index")   # 10-28 packed clips: rows in their clips' segments
                shrunk[:late_queries["used"]] = (flat[:late_queries["used"]] if native_index is None
                                                 else flat[native_index.to(device)])
                hidden = shrunk[None] if hidden.ndim == 3 else shrunk
                rope_freqs, inverse_indices, combined_indices, cu_seqlens, max_seqlen, camera_branch = (
                    before_queries[key] for key in ("rope_freqs", "inverse_indices", "combined_indices", "cu_seqlens",
                                                    "max_seqlen", "camera_branch"))
                native = None   # 10-26: after attention-/branch-only lanes end, the remaining blocks are plain blocks
            if late_queries is not None and block_id == late_queries["start"]:
                # 10-25 late frame queries (diffsynth.nvs.frame_query_tokens): from here on the extended sequence,
                # every query row starting from its latent's hidden row.
                lq = late_queries
                if (lq.get("branch_only") or lq.get("attention_only")) and lq.get("native_index") is not None:
                    raise ValueError("Branch- and attention-only lanes take one clip per forward")
                if lq.get("branch_only") or lq.get("attention_only"):   # the native rows keep their own MLP rows
                    used = int(lq["used"])
                    native = dict(used=used, rope_freqs=rope_freqs[:used], combined_indices=combined_indices[:used],
                                  cu_seqlens=torch.tensor([0, used], device=device, dtype=torch.int32),
                                  max_seqlen=used, mode="attention" if lq.get("attention_only") else "branch")
                flat = hidden[0] if hidden.ndim == 3 else hidden
                before_queries = dict(seq_len=flat.shape[0], rope_freqs=rope_freqs, inverse_indices=inverse_indices,
                                      combined_indices=combined_indices, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen,
                                      camera_branch=camera_branch)
                grown = flat.new_zeros(lq["seq_len"], flat.shape[-1])
                if lq.get("native_index") is None:
                    grown[:lq["used"]] = flat[:lq["used"]]
                else:   # 10-28 packed clips (diffsynth.nvs.frame_query_tokens.extend_packed_group): every clip's rows
                    # move to its segment of the extended sequence, its query rows after them
                    grown[lq["native_index"].to(device)] = flat[:lq["used"]]
                source = lq["source"].to(device)
                # pool 1: the latent's own row; coarser lanes (10-25 night) and registers (10-26): its cell's mean
                from ..nvs.frame_query_tokens import lane_start_rows
                rows = lane_start_rows(flat, source)
                embed = getattr(self, "frame_query_embed", None)
                if embed is not None:   # 10-25: which frame a query row is (frame 0 shares its latent's position)
                    rows = rows + embed[lq["frame_index"].to(device)].to(rows.dtype)
                grown[lq["query"].to(device)] = rows
                hidden = grown[None] if hidden.ndim == 3 else grown
                rope_freqs = self.rope(lq["img_position_ids"]).to(device)
                inverse_indices = lq["inverse_indices"].view(-1).to(device=device, dtype=torch.long)
                combined_indices = (inverse_indices * MINIMAX_H3_ADALN_MODALITY_NUM
                                    + lq["token_tags"].view(-1).to(device=device, dtype=torch.long).clamp(min=0))
                cu_seqlens = lq["cu_seqlens"].to(device=device, dtype=torch.int32)
                max_seqlen = int(lq["max_seqlen"])
                if camera_branch is not None:
                    camera_branch = lq["camera_branch"]
            hidden = gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing and block_id % checkpoint_every == 0 and block_id < keep_from,
                use_gradient_checkpointing_offload,
                hidden,
                t_emb=t_emb,
                combined_indices=combined_indices,
                rope_freqs=rope_freqs,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                **({} if camera_prope is None else {"camera_prope": camera_prope}),
                **({} if view_rope is None else {"view_rope": view_rope}),
                **({} if camera_rows is None else {"camera_rows": camera_rows}),
                **({} if camera_branch is None else {"camera_branch": camera_branch}),
                **({} if native is None else {"native": native}),
            )
            if control_hints is not None and block_id in control_hints:
                hidden = hidden + control_hints[block_id].to(hidden.device, hidden.dtype)
            if block_id in tap_blocks:   # 10-25 phase readout taps (diffsynth.nvs.phase_readout)
                tap_rows.append(hidden)

        if readout_on:
            # 10-25 phase readout: per-frame queries of 4-frame video latents, composed into their output rows.
            video_logits, audio_logits, final_rows = self.final_layer(hidden, t_emb=t_emb,
                                                                      inverse_indices=inverse_indices,
                                                                      return_hidden=True)
            video_logits = video_logits + readout(final_rows, camera_branch, phase_readout_layout,
                                                  tap_rows=tap_rows, late_queries=late_queries).to(video_logits.dtype)
        else:
            video_logits, audio_logits = self.final_layer(hidden, t_emb=t_emb, inverse_indices=inverse_indices)
            if readout is not None and torch.is_grad_enabled() and any(p.requires_grad for p in readout.parameters()):
                # DDP-safe (image steps, camera-free passes): every readout parameter gets a zero gradient.
                video_logits = video_logits + 0.0 * sum(p.sum() for p in readout.parameters()).to(video_logits.dtype)

        embed = getattr(self, "frame_query_embed", None)
        if (embed is not None and late_queries is None and torch.is_grad_enabled() and embed.requires_grad):
            # DDP-safe (image steps, steps without late queries): the frame query embedding gets a zero gradient.
            video_logits = video_logits + 0.0 * embed.sum().to(video_logits.dtype)
        encoder = getattr(self, "camera_token_mlp", None)
        if (getattr(self, "frame_query_camera", False) and encoder is not None and camera_tokens is None
                and torch.is_grad_enabled() and any(p.requires_grad for p in encoder.parameters())):
            # DDP-safe (image steps, steps without frame queries): the per-frame camera token encoder (10-25) gets
            # zero gradients.
            video_logits = video_logits + 0.0 * sum(p.sum() for p in encoder.parameters()).to(video_logits.dtype)
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device))
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(f"update_mask length mismatch: {update_mask.shape[0]} != {video_logits.shape[0]}")
            video_logits = video_logits * update_mask.unsqueeze(-1)
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits
