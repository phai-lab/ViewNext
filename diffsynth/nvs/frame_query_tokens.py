"""Coarse per-frame query tokens for 4-frame video latents (10-25, framecompose /goal; the user's "frame queries").

Why. The camera of every frame of a 4-frame latent reaches its own camera-branch slot, and halfway through the DiT
the four frames leave changes of the same size in the latent's residual stream; the later blocks then amplify the
last frame's change about 60x and the first frame's about 5x (framecompose diag/sensitivity), the pretrained video
prior that a group looks like its newest frame. Training signals that ask every frame to follow its own camera
(per-frame rotation jitter, frame substitution) move frames 1-2 a little and frame 0 not at all. In the 10-08 frame
queries (every frame its own full set of DiT rows, outputs averaged) each frame's camera lives in a residual stream
of its own and the trajectory geometry halved its gap to image mode, at 3.25x the DiT rows.

Late expansion (``start`` K > 0, pool 1; 10-25: the first frame's camera is lost in the later blocks): the query rows
exist from block K on, each starting from its latent's hidden rows at that block, so the first K blocks run on the
native rows alone; ``frames`` may leave out frame 3, which the latent itself follows.

What. Alongside the native rows, every 4-frame target latent gets four sets of query rows, one per frame, at a
``pool``-times coarser grid: the latent's noisy patch tokens average-pooled ``pool`` x ``pool`` in latent space and
embedded by the DiT's own patch projection, with frame k's RoPE time (the latent's time, which is its first frame's,
plus k frames of H3's native frame spacing), the centre of their native cells as (row, column), frame k's UCPE ray
transforms for the coarser cells in every camera-branch slot, and the scene's timestep. They take part in every block
(full attention, the camera branch, a phase readout's keys); their own outputs are dropped. No parameter is added, so a
run from an adapter without them starts from that adapter's weights. Pool 2 adds a quarter of a frame's rows per
frame: +45% sequence at 256 with 8 contexts, about +20% at 768, against 3.25x for full-resolution frame queries.
"""
import torch
import torch.nn.functional as F

from ..models.minimax_h3_dit import patchify_video

# 8 (10-25, the user's per-frame token): at 256 (a 16 x 16 latent grid) the pool covers the whole grid, so every
# 4-frame latent gets four rows, one token per frame (its latent's mean, frame k's time, its centre ray).
FRAME_QUERY_POOLS = (1, 2, 4, 8)
FRAME_SPACING = 5.0 / 3.0   # MiniMaxH3Unit_PackedSequenceBuilder._FRAME_RESCALE: one frame of H3's video time grid
SEQUENCE_ALIGN = 64         # MiniMaxH3Unit_PackedSequenceBuilder._SEQ_ALIGN


ALL_FRAMES = (0, 1, 2, 3)


def frame_query_rows(latents, four, pool, frames=ALL_FRAMES):
    """``latents`` [1, 24, V, h, w] -> the query rows [len(frames) * len(four) * cells, 96], latent-major, frame
    inner."""
    views = latents[0][:, list(four)]                                          # [24, n, h, w]
    pooled = F.avg_pool2d(views.transpose(0, 1).float(), pool).to(latents.dtype)   # [n, 24, h/p, w/p]
    return patchify_video(pooled.repeat_interleave(len(frames), 0).transpose(0, 1)[None])


def select_frames(matrices, frames):
    """The query transforms ``[4 * L4, cells, 2, 4, 4]`` (``frame_query_matrices``) of the listed frames only."""
    if tuple(frames) == ALL_FRAMES:
        return matrices
    return matrices.unflatten(0, (-1, 4))[:, list(frames)].flatten(0, 1)


def extend_packed(packed, tokens, latent_h, latent_w, pool, frames=ALL_FRAMES, time_offset=0., lane_time="frame",
                  sparse=False, registers=0, singles=()):
    """A single-scene video packing with the query rows appended after the visual rows (positions, tags, bounds).
    ``time_offset`` (10-25, frame 0's lane): every query row's time moves by that many frames, so with 0.5 frame k
    sits at the latent's time + (k + 0.5) frames and frame 0's rows no longer share their latent's rows' position (the
    lanes keep their spacing; diag/query_lanes: frame 0's lane stays the closest to the native row).
    ``lane_time`` "latent" (10-26 lane probe, diagnostics only): every query row at its latent's own time. No frames
    (10-26 lane probe): no query rows, the packing as it is apart from the alignment. ``sparse`` (10-26, pool 1): one
    lane per 4-frame latent instead of one per frame, each cell at frame ``sparse_frames`` of ``frames`` (its time,
    its frame index). ``registers`` G (10-26, pool 1): every frame's rows are the G x G ``register_cells`` of the
    latent's token grid (adaptive bins: cell-mean sources padded with -1, centres at the cells' fractional
    positions). ``singles`` (10-27, registers on every frame): these single-frame views (contexts, single-frame
    targets, image NVS views) get one register set each, at their own time, after the 4-frame latents' rows."""
    four = list(packed.get("four_frame_latents", ()))
    singles = list(singles)
    if singles and (not registers or tuple(frames) != ALL_FRAMES or set(singles) & set(four)):
        raise ValueError("Single-frame registers take registers for every frame of the 4-frame latents too")
    img_pos = packed["img_pos"]
    used = int(packed["cu_seqlens"][1])
    # One scene: [0, used] or [0, used, seq_len] (the padding as its own segment, as the packing builder writes it).
    if (packed["cu_seqlens"].numel() not in (2, 3) or int(img_pos.max()) >= used or latent_h % (2 * pool)
            or latent_w % (2 * pool)):
        raise ValueError("Frame queries need one scene and a latent grid divisible by twice the pool")
    cells_h, cells_w = latent_h // (2 * pool), latent_w // (2 * pool)
    cells = cells_h * cells_w
    if sparse and (pool != 1 or not frames):
        raise ValueError("Sparse lanes take pool 1 and the frames they cycle through")
    if registers and (pool != 1 or sparse):
        raise ValueError("Registers take pool 1 and full lanes")
    cell_frames = sparse_frames(latent_h, latent_w, frames, img_pos.device) if sparse else None
    if registers:
        members, fractions = register_cells(latent_h, latent_w, registers, img_pos.device)
        cells = registers * registers
    count = ((1 if sparse else len(frames)) * len(four) + len(singles)) * cells
    device = img_pos.device
    new_used = used + count
    seq_len = -(-new_used // SEQUENCE_ALIGN) * SEQUENCE_ALIGN
    positions = packed["img_position_ids"]
    out = positions.new_zeros(1, seq_len, positions.shape[-1])
    out[:, :used] = positions[:, :used]
    rows, sources, frame_index = [], [], []
    for view, view_frames in [(view, frames) for view in four] + [(view, (0,)) for view in singles]:
        native = positions[0, img_pos[view * tokens:(view + 1) * tokens]]       # [tokens, 3]: (t, row, column)
        grid = native[:, 1:].reshape(latent_h // 2 // pool, pool, latent_w // 2 // pool, pool, 2)
        centres = grid.mean(dim=(1, 3)).reshape(cells_h * cells_w, 2)
        if registers:   # the cells' centres on the native rows' (linear) position grid
            lattice = native[:, 1:].reshape(latent_h // 2, latent_w // 2, 2)
            centres = torch.stack((interpolate(lattice[:, 0, 0], fractions[:, 0]),
                                   interpolate(lattice[0, :, 1], fractions[:, 1])), dim=1).to(centres.dtype)
        if sparse:   # one lane, each cell its own frame's time (pool 1: a cell is a native row)
            times = (float(native[0, 0]) + cell_frames.double() * FRAME_SPACING).to(centres.dtype)
            rows.append(torch.cat((times[:, None], centres), dim=1))
            sources.append(img_pos[view * tokens:(view + 1) * tokens])
            frame_index.append(cell_frames)
            continue
        for k in view_frames:
            time = native[0, 0] + (0. if lane_time == "latent" else (k + time_offset) * FRAME_SPACING)
            rows.append(torch.cat((torch.full_like(centres[:, :1], float(time)), centres), dim=1))
            # pool 1: the latent's own rows; pool > 1 (10-25 night): each cell's pool x pool native rows, whose mean
            # starts a late lane row
            own = img_pos[view * tokens:(view + 1) * tokens]
            if registers:
                sources.append(torch.where(members >= 0, own[members.clamp(min=0)], -1))
            else:
                sources.append(own if pool == 1 else own.reshape(cells_h, pool, cells_w, pool).permute(0, 2, 1, 3)
                               .reshape(cells, pool * pool))
            frame_index.append(torch.full((cells,), k, dtype=torch.long, device=device))
    if rows:
        out[0, used:new_used] = torch.cat(rows).to(out)
    tags = packed["token_tags"].new_full((seq_len,), -1)
    tags[:used] = packed["token_tags"][:used]
    query_pos = torch.arange(used, new_used, device=device, dtype=img_pos.dtype)
    tags[query_pos] = packed["token_tags"][img_pos[0]]
    extended = dict(packed, img_pos=torch.cat((img_pos, query_pos)), img_position_ids=out, token_tags=tags,
                    seq_len=seq_len, max_seqlen=new_used,
                    cu_seqlens=torch.tensor([0, new_used] + ([seq_len] if seq_len > new_used else []),
                                            device=packed["cu_seqlens"].device, dtype=torch.int32),
                    scene_index=torch.zeros(seq_len, dtype=torch.long, device=device))
    empty = torch.zeros(0, dtype=torch.long, device=device)
    extended["frame_query_sources"] = torch.cat(sources) if sources else empty    # [rows] or [rows, pool * pool]
    extended["frame_query_used"] = used
    extended["frame_query_index"] = torch.cat(frame_index) if frame_index else empty   # each query row's frame (0-3)
    return extended, query_pos


def extend_packed_group(packed, tokens, latent_h, latent_w, pool, frames=ALL_FRAMES, time_offset=0., registers=0):
    """10-28 packed clips (``diffsynth.nvs.video.pack_video_scenes``): every clip's query rows inside its own attention
    segment, ``[text_0 | rows_0 | queries_0 | text_1 | rows_1 | queries_1 | ... | pad]``, each clip laid out exactly as
    ``extend_packed`` lays out one clip (positions, tags, sources, frames). One clip's native rows are the prefix of
    its extended sequence; here they move to their clip's segment, so the result also holds
    ``frame_query_native_index``, the extended position of every row of the packed native sequence
    (``frame_query_used`` of them), and the sources index the packed native sequence."""
    parts, empty = packed["scene_packings"], torch.zeros(0, dtype=torch.long, device=packed["img_pos"].device)
    native_offsets, extended_offsets = [0], [0]
    pieces = []
    for part in parts:
        extended, query_pos = extend_packed(part, tokens, latent_h, latent_w, pool, frames, time_offset,
                                            registers=registers, singles=part.get("register_singles", ()))
        pieces.append((extended, query_pos))
        native_offsets.append(native_offsets[-1] + int(part["cu_seqlens"][1]))
        extended_offsets.append(extended_offsets[-1] + int(extended["cu_seqlens"][1]))
    if native_offsets[-1] != int(packed["cu_seqlens"][-2]) and native_offsets[-1] != int(packed["cu_seqlens"][-1]):
        raise ValueError("The clip layouts do not add up to the packed sequence")
    used = extended_offsets[-1]
    seq_len = -(-used // SEQUENCE_ALIGN) * SEQUENCE_ALIGN
    first = pieces[0][0]
    out = first["img_position_ids"].new_zeros(1, seq_len, first["img_position_ids"].shape[-1])
    tags = first["token_tags"].new_full((seq_len,), -1)
    scene_index = torch.zeros(seq_len, dtype=torch.long, device=empty.device)
    img_pos, query, sources, frame_index, native_index = [], [], [], [], []
    for index, ((extended, query_pos), native, offset) in enumerate(zip(pieces, native_offsets, extended_offsets)):
        length = int(extended["cu_seqlens"][1])
        out[0, offset:offset + length] = extended["img_position_ids"][0, :length]
        tags[offset:offset + length] = extended["token_tags"][:length]
        scene_index[offset:offset + length] = index
        img_pos.append(extended["img_pos"] + offset)
        query.append(query_pos + offset)
        source = extended["frame_query_sources"]
        sources.append(torch.where(source >= 0, source + native, source))
        frame_index.append(extended["frame_query_index"])
        native_index.append(torch.arange(int(extended["frame_query_used"]), device=empty.device) + offset)
    result = dict(packed, img_pos=torch.cat(img_pos), img_position_ids=out, token_tags=tags, seq_len=seq_len,
                  max_seqlen=max(int(extended["cu_seqlens"][1]) for extended, _ in pieces),
                  cu_seqlens=torch.tensor(extended_offsets + ([seq_len] if seq_len > used else []),
                                          device=packed["cu_seqlens"].device, dtype=torch.int32),
                  scene_index=scene_index)
    result["frame_query_sources"] = torch.cat(sources) if sources else empty
    result["frame_query_used"] = native_offsets[-1]
    result["frame_query_index"] = torch.cat(frame_index) if frame_index else empty
    result["frame_query_native_index"] = torch.cat(native_index)
    return result, torch.cat(query)


def sort_camera_rows(camera_prope):
    """``camera_prope_inputs`` with its rows in increasing sequence order (the camera branch's requirement), for packed
    clips, whose native rows and query rows interleave clip by clip."""
    order = torch.argsort(camera_prope["index"])
    return dict(camera_prope, **{key: camera_prope[key][order] for key in ("index", "query", "key_value", "output")})


def lane_start_rows(hidden, source):
    """The rows late lanes start from: ``source`` [rows] the latent's own rows, ``[rows, members]`` each cell's mean
    (10-25 night coarse lanes), members padded with -1 for adaptive register cells (10-26)."""
    if source.ndim == 1:
        return hidden[source]
    if bool((source < 0).any()):
        valid = (source >= 0)[..., None]
        return ((hidden[source.clamp(min=0)].float() * valid).sum(1) / valid.sum(1)).to(hidden.dtype)
    return hidden[source].float().mean(1).to(hidden.dtype)


def register_cells(latent_h, latent_w, grid, device=None):
    """10-26 registers: the G x G cells of a latent's (latent_h / 2) x (latent_w / 2) token grid, row-major. Returns
    each cell's member tokens ``[G * G, max members]`` (raster indices, -1 padded; adaptive bins as
    ``F.adaptive_avg_pool2d``: rows floor(i n / G) .. ceil((i + 1) n / G) - 1) and its centre in fractional token
    coordinates ``[G * G, 2]`` (row, column; (i + 0.5) n / G - 0.5, the normalized point (i + 0.5) / G)."""
    rows, columns = latent_h // 2, latent_w // 2
    if grid > min(rows, columns):
        raise ValueError("A register grid cannot be finer than the token grid")
    bins = lambda n: [(i * n // grid, -(-(i + 1) * n // grid)) for i in range(grid)]
    cells = [[r * columns + c for r in range(r0, r1) for c in range(c0, c1)]
             for r0, r1 in bins(rows) for c0, c1 in bins(columns)]
    width = max(map(len, cells))
    members = torch.tensor([cell + [-1] * (width - len(cell)) for cell in cells], dtype=torch.long, device=device)
    centre = lambda n: (torch.arange(grid, dtype=torch.float64, device=device) + 0.5) * n / grid - 0.5
    fractions = torch.stack(torch.meshgrid(centre(rows), centre(columns), indexing="ij"), dim=-1).reshape(-1, 2)
    return members, fractions


def interpolate(values, at):
    """``values`` [n] sampled at 0..n-1, linearly interpolated at the fractional indices ``at``."""
    values = values.double()
    if len(values) == 1:
        return values.expand(len(at))
    low = at.floor().clamp(0, len(values) - 2)
    return values[low.long()] + (values[low.long() + 1] - values[low.long()]) * (at - low)


def sparse_frames(latent_h, latent_w, frames, device=None):
    """10-26 sparse lanes: the frame each cell of a 4-frame latent's one lane takes, ``frames[(row + column) %
    len(frames)]`` on the latent's (latent_h / 2) x (latent_w / 2) token grid in raster order (diagonal stripes; with
    three frames every 3 x 3 window holds each three times)."""
    rows = torch.arange(latent_h // 2, device=device)[:, None]
    columns = torch.arange(latent_w // 2, device=device)[None, :]
    return torch.tensor(list(frames), dtype=torch.long, device=device)[((rows + columns) % len(frames)).flatten()]


def select_sparse(matrices, cell_frames):
    """The query transforms ``[4 * L4, cells, 2, 4, 4]`` (``frame_query_matrices``, pool 1) of the sparse lanes: each
    cell's own frame, ``[L4, cells, 2, 4, 4]``."""
    per = matrices.unflatten(0, (-1, 4))                                       # [L4, 4, cells, 2, 4, 4]
    index = cell_frames.to(per.device)[None, None, :, None, None, None].expand(per.shape[0], 1, -1, *per.shape[3:])
    return per.gather(1, index).squeeze(1)


def checker_frames(latent_h, latent_w, device=None):
    """10-26 native checkerboard: the frame (0-3) each native row of a 4-frame latent takes, ``2 * (row % 2) + column %
    2`` on its latent's (latent_h / 2) x (latent_w / 2) token grid, in the rows' raster order."""
    rows = torch.arange(latent_h // 2, device=device)[:, None] % 2
    columns = torch.arange(latent_w // 2, device=device)[None, :] % 2
    return (2 * rows + columns).flatten()


def checker_packed(packed, tokens, latent_h, latent_w):
    """The late-window packing of the native checkerboard: no query rows, and every native row of a 4-frame latent at
    the RoPE time of its checker frame (the latent's time + that many frames). Returns the packing, the (empty) query
    positions and each four-frame row's frame ``[len(four) * tokens]``."""
    extended, query_pos = extend_packed(packed, tokens, latent_h, latent_w, 1, frames=())
    frames = checker_frames(latent_h, latent_w, packed["img_pos"].device)
    if len(frames) != tokens:
        raise ValueError("The native checkerboard needs the latent grid of the packed rows")
    positions = extended["img_position_ids"].clone()
    img_pos = packed["img_pos"]
    for view in packed["four_frame_latents"]:
        rows = img_pos[view * tokens:(view + 1) * tokens]
        positions[0, rows, 0] = positions[0, rows, 0] + (frames * FRAME_SPACING).to(positions)
    extended["img_position_ids"] = positions
    return extended, query_pos, frames.repeat(len(packed["four_frame_latents"]))


def native_rows_checker(camera_prope, four, tokens, frames):
    """``camera_prope_inputs`` with every slot of each 4-frame latent row set to its checker frame's transforms
    (``frames`` [len(four) * tokens], ``checker_packed``)."""
    if camera_prope["query"].ndim != 4:
        raise ValueError("The native checkerboard needs a slotted camera branch")
    rows = torch.cat([torch.arange(view * tokens, (view + 1) * tokens) for view in four]).to(camera_prope["query"].device)
    out = dict(camera_prope)
    index = frames.to(rows.device)[:, None, None, None]
    for key in ("query", "key_value", "output"):
        value = camera_prope[key].clone()
        picked = value[rows].gather(1, index.expand(-1, 1, *value.shape[2:]))
        value[rows] = picked.expand(-1, value.shape[1], -1, -1)
        out[key] = value
    return out


def native_rows_frame0(camera_prope, four, tokens, frame=0):
    """``camera_prope_inputs`` (slotted, [rows, slots, 4, 4]) with every slot of the 4-frame latents' native rows set to
    slot ``frame``'s transforms (that frame's camera; 10-25 night ``native_frame0``, 10-26 any frame). The native rows
    are the first ``V * tokens`` entries in view order (``camera_prope_inputs`` over ``img_pos``)."""
    if camera_prope["query"].ndim != 4:
        raise ValueError("native_frame0 needs a slotted camera branch")
    rows = torch.cat([torch.arange(view * tokens, (view + 1) * tokens) for view in four]).to(camera_prope["query"].device)
    out = dict(camera_prope)
    for key in ("query", "key_value", "output"):
        value = camera_prope[key].clone()
        value[rows] = value[rows, frame:frame + 1].expand(-1, value.shape[1], -1, -1)
        out[key] = value
    return out


def drop_native_rows(camera_prope, views, tokens):
    """``camera_prope_inputs`` without the native rows of ``views`` (10-27 ``native_branch`` False: the 4-frame
    latents', rows that show four frames; "none": every view's, the cameras only through registers). The native rows
    are the first ``V * tokens`` entries in view order; any query rows after them are kept."""
    keep = torch.ones(len(camera_prope["index"]), dtype=torch.bool, device=camera_prope["index"].device)
    for view in views:
        keep[view * tokens:(view + 1) * tokens] = False
    return dict(camera_prope, **{key: camera_prope[key][keep] for key in ("index", "query", "key_value", "output")})


def append_query_cameras(camera_prope, matrices, query_pos, slots):
    """``camera_prope_inputs`` of the native rows plus the query rows' transforms (``matrices`` [Q, cells, 2, 4, 4],
    the same frame in every slot)."""
    flat = matrices.to(device=camera_prope["index"].device, dtype=torch.float32).flatten(0, 1)   # [rows, 2, 4, 4]
    projection, inverse = flat[:, 0], flat[:, 1]
    expand = lambda m: m[:, None].expand(-1, slots, -1, -1) if camera_prope["query"].ndim == 4 else m
    return dict(camera_prope, index=torch.cat((camera_prope["index"], query_pos.to(camera_prope["index"]))),
                query=torch.cat((camera_prope["query"], expand(projection.transpose(-1, -2)))),
                key_value=torch.cat((camera_prope["key_value"], expand(inverse))),
                output=torch.cat((camera_prope["output"], expand(projection))))
