"""Save/load H3 NVS projection plus optional PEFT LoRA as one adapter."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .camera_adaln import (camera_adaln_density, camera_adaln_gates, camera_adaln_hidden, camera_adaln_knots,
                           camera_adaln_spec)
from .camera_tokens import camera_token_spec, frame_token_spec


FORMAT = "latentnvs-minimax-h3-framecrafter-v1"
LORA_TARGETS = ["qkv_proj", "out_proj", "fc1", "fc2"]
# The DiT's text token refiner reuses these layer names. Trained with captions (cap1013, 10-16), its LoRA scaled the
# second refiner MLP's output ~400x and collapsed every caption to one feature direction, so the text stopped
# mattering. Passed as lora_exclude (a PEFT exclude_modules regex), it keeps the refiner's pretrained mapping.
TEXT_REFINER = r"token_refiner\..*"


def configure_training(nvs, lora_rank=32, lora_exclude=None):
    """Freeze the backbone; train the NVS projection and optional H3 LoRA.

    Call on a resident, unquantized DiT before constructing an optimizer/DDP.
    Rank zero trains only the new input projection. VAE and text stay frozen.
    ``lora_exclude`` is a regex of DiT module names kept out of the LoRA, e.g. ``TEXT_REFINER``.
    """
    if lora_rank < 0:
        raise ValueError("lora_rank must be nonnegative")
    if lora_exclude is not None and not lora_rank:
        raise ValueError("lora_exclude needs a LoRA rank")
    if hasattr(nvs, "nvs_adapter_config"):
        raise ValueError("NVS adapters have already been configured on this pipeline")
    dit = nvs.pipe.dit
    if getattr(dit, "vram_management_enabled", False):
        raise ValueError("Configure NVS training on a resident DiT, without inference offloading")
    nvs.requires_grad_(False)
    if lora_rank:
        from peft import LoraConfig, inject_adapter_in_model
        inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=lora_rank, target_modules=LORA_TARGETS,
                                           exclude_modules=lora_exclude), dit)
    if hasattr(dit, "nvs_condition_proj"):   # absent in UCPE-style clean-context runs (10-06)
        dit.nvs_condition_proj.requires_grad_(True)
    for name in ("video_ray_proj", "camera_token_mlp"):
        if hasattr(dit, name):
            getattr(dit, name).requires_grad_(True)
    for block in dit.blocks:
        if hasattr(block, "camera_adaln"):
            block.camera_adaln.requires_grad_(True)
        if hasattr(block, "camera_branch"):
            block.camera_branch.requires_grad_(True)
        if hasattr(block.attn, "prope_gate"):
            block.attn.prope_gate.requires_grad_(True)
        if hasattr(block.attn, "prope_logit"):
            block.attn.prope_logit.requires_grad_(True)
    if hasattr(dit, "phase_readout"):   # 10-25 (diffsynth.nvs.phase_readout)
        dit.phase_readout.requires_grad_(True)
    if hasattr(dit, "frame_query_embed"):   # 10-25 (diffsynth.nvs.frame_query_tokens, late queries)
        dit.frame_query_embed.requires_grad_(True)
    # Keep optimizer updates in float32, including when the backbone is bf16.
    for param in dit.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    nvs.nvs_adapter_config = dict(format=FORMAT, backbone_class=type(dit).__name__,
                                 hidden_size=dit.hidden_size, lora_rank=lora_rank,
                                 lora_targets=LORA_TARGETS,
                                 context_mode=getattr(nvs, "context_mode", "noisy"),
                                 conditioning_mode=getattr(nvs, "conditioning_mode", "nvs"))
    if nvs.conditioning_mode == "ref2va":
        nvs.nvs_adapter_config["ref2va_position_mode"] = nvs.ref2va_position_mode
    # Adapters with LoRA on every target layer omit the key, so their metadata is unchanged.
    if lora_exclude is not None:
        nvs.nvs_adapter_config["lora_exclude"] = lora_exclude
    # Adapters with the input projection omit the key, so their metadata is unchanged.
    if not hasattr(dit, "nvs_condition_proj"):
        nvs.nvs_adapter_config["condition_projection"] = False
    # Ray-only adapters omit the keys, so their metadata is unchanged.
    from ..pipelines.minimax_h3_nvs import camera_config
    nvs.nvs_adapter_config.update(camera_config(nvs))
    # Adapters with every view at temporal position zero omit the key, so their metadata is unchanged.
    if getattr(nvs, "view_time", "zero") != "zero":
        nvs.nvs_adapter_config["view_time"] = nvs.view_time
    # Adapters without a phase readout omit the key, so their metadata is unchanged.
    if hasattr(dit, "phase_readout"):
        nvs.nvs_adapter_config["phase_readout"] = dict(dit.phase_readout.spec)
    # Adapters without frame query rows omit the key (10-25, diffsynth.nvs.frame_query_tokens; no parameters).
    if getattr(nvs, "frame_query_pool", 0):
        nvs.nvs_adapter_config["frame_queries"] = nvs.frame_query_config()
    # Image NVS adapters omit the task keys, so their metadata is unchanged.
    if hasattr(nvs, "adapter_task_config"):
        nvs.nvs_adapter_config.update(nvs.adapter_task_config())
    nvs.train()
    # Trainers using --remote-vae hold no VAE.
    if nvs.pipe.video_vae is not None:
        nvs.pipe.video_vae.eval()
    if nvs.pipe.text_encoder is not None:
        nvs.pipe.text_encoder.eval()
    return [param for param in dit.parameters() if param.requires_grad]


def fuse_base_lora(dit, path, *, scale=1.0, state=None):
    """Add a LoRA's update into the frozen DiT weights and return the fused layer names.

    For training-only base adapters such as the MiniMax-H3 DeCFG training adapter: call before
    ``configure_training`` so the NVS LoRA trains on top; inference loads the NVS adapter on the plain base.
    Every LoRA pair must match a DiT Linear, so a layout mismatch fails instead of skipping layers.
    ``state`` may hold the file's tensors when they were already read, e.g. broadcast.
    """
    from ..utils.lora.general import GeneralLoRALoader
    pairs = GeneralLoRALoader().convert_state_dict(load_file(str(path)) if state is None else state)
    names = sorted(key[:-len(".lora_B.weight")] for key in pairs if key.endswith(".lora_B.weight"))
    modules = dict(dit.named_modules())
    missing = [name for name in names if not isinstance(modules.get(name), torch.nn.Linear)]
    if not names or missing:
        raise ValueError(f"{path}: {len(missing)} of {len(names)} LoRA layers have no matching DiT Linear, "
                         f"e.g. {missing[:3]}")
    with torch.no_grad():
        for name in names:
            weight = modules[name].weight
            up = pairs[name + ".lora_B.weight"].to(weight.device, torch.float32)
            down = pairs[name + ".lora_A.weight"].to(weight.device, torch.float32)
            if (up.shape[0], down.shape[1]) != tuple(weight.shape):
                raise ValueError(f"{path}: LoRA for {name} has shape {(up.shape[0], down.shape[1])}, "
                                 f"the DiT weight {tuple(weight.shape)}")
            # Sum in float32 so the update is rounded once, into the weight's own dtype.
            weight.copy_((weight.float() + scale * (up @ down)).to(weight.dtype))
    return names


def is_adapter_parameter(name):
    """Whether a DiT parameter name belongs to the adapter (the trained projection, camera and LoRA tensors)."""
    return (name.startswith(("nvs_condition_proj.", "video_ray_proj.", "camera_token_mlp."))
            or ".camera_adaln." in name or ".camera_branch." in name or ".lora_A." in name or ".lora_B." in name
            or name.endswith(".prope_gate") or ".prope_logit." in name or name.startswith("phase_readout.")
            or name == "frame_query_embed")


def adapter_state(nvs):
    """CPU copies of the trained projection and LoRA tensors, with the adapter config."""
    # Always copy: ``.cpu()`` would alias CPU parameters, which a later update would then change.
    state = {name: value.detach().to("cpu", copy=True).contiguous()
             for name, value in nvs.pipe.dit.named_parameters() if is_adapter_parameter(name)}
    return state, json.loads(json.dumps(nvs.nvs_adapter_config))


def save_adapter(nvs, path, *, snapshot=None):
    """Export only the trained projection and LoRA; backbone weights stay separate.

    ``snapshot`` may hold an earlier ``adapter_state(nvs)`` result to write instead.
    """
    state, config = adapter_state(nvs) if snapshot is None else snapshot
    save_file(state, str(path), metadata={"nvs_config": json.dumps(config)})


VIDEO_TASK_KEYS = ("task", "video_format", "video_context_time", "latent_camera_frame")


def image_nvs_config(config):
    """The image NVS adapter config inside a video adapter trained jointly on image NVS (``image_nvs`` in its metadata,
    10-23): its image scenes used the same weights in image NVS's own packing, so without the video task keys it is
    an image NVS adapter. Video-only weights (group rays) have no image counterpart, so such adapters are refused."""
    if config.get("group_rays"):
        raise ValueError("A jointly trained adapter with video group rays has no image NVS form")
    # 10-26: frame query rows (lanes) only exist on 4-frame video latents and plain lanes hold no weights, so the image
    # form drops their setting (lanes with weights, e.g. a frame embedding, still fail the state check).
    image = {key: value for key, value in config.items() if key not in (*VIDEO_TASK_KEYS, "frame_queries")}
    queries = config.get("frame_queries") or {}
    if queries.get("scope") == "all":   # 10-27 registers on every frame: image views have theirs too
        image["frame_queries"] = dict(registers=queries["registers"], start=queries.get("start", 0), scope="all",
                                      native_branch=queries.get("native_branch", True))
    return image


def load_adapter(nvs, path, *, training=False, state=None):
    """Restore a complete adapter on the same native/Comfy H3 backbone layout.

    ``state`` may hold the file's tensors when they were already read, e.g. broadcast. A video adapter trained jointly
    on image NVS also loads into an image NVS pipeline (``image_nvs_config``).
    """
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        config = json.loads((handle.metadata() or {}).get("nvs_config", "{}"))
    expected_config = dict(format=FORMAT, backbone_class=type(nvs.pipe.dit).__name__,
                           hidden_size=nvs.pipe.dit.hidden_size, lora_targets=LORA_TARGETS)
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError("Adapter format/backbone does not match this H3 NVS pipeline")
    task_config = nvs.adapter_task_config() if hasattr(nvs, "adapter_task_config") else {}
    if config.get("task") == "video" and config.get("image_nvs") and task_config.get("task", "nvs") == "nvs":
        config = image_nvs_config(config)
    if config.get("task", "nvs") != task_config.get("task", "nvs") or any(
            config.get(key) != value for key, value in task_config.items()):
        raise ValueError(f"Adapter task {config.get('task', 'nvs')} does not match this pipeline")
    # Adapters trained on a base with another LoRA merged into its weights only work on that same base.
    if config.get("base_lora") != getattr(nvs, "base_lora", None):
        raise ValueError(f"Adapter needs a base with LoRA {config.get('base_lora')!r} merged into it; "
                         f"this pipeline's base has {getattr(nvs, 'base_lora', None)!r}")
    if config.get("group_rays"):
        if not hasattr(nvs, "enable_group_rays"):
            raise ValueError("Adapter uses video group rays; load it into a video pipeline")
        nvs.enable_group_rays()
    if config.get("video_context_time"):   # 10-23: video contexts on keyframe slots; earlier adapters omit the key
        nvs.set_video_context_time(config["video_context_time"])
    state = load_file(str(path)) if state is None else state
    # Adapters predating the key were trained with noised context in the main stream.
    nvs.context_mode = config.setdefault("context_mode", "noisy")
    nvs.conditioning_mode = config.setdefault("conditioning_mode", "nvs")
    # Previously published Ref2VA adapters used native ordered positions.
    nvs.set_ref2va_position_mode(config.get("ref2va_position_mode", "native"))
    if nvs.conditioning_mode not in ("nvs", "ref2va") or nvs.context_mode not in ("clean", "noisy"):
        raise ValueError("Invalid adapter reference conditioning mode")
    # Adapters predating camera PRoPE used additive rays only.
    nvs.set_camera_encoding(config.get("camera_encoding", "rays"), config.get("prope"),
                            adaln_knots=camera_adaln_knots(config.get("camera_adaln")),
                            adaln_gates=camera_adaln_gates(config.get("camera_adaln")),
                            adaln_hidden=camera_adaln_hidden(config.get("camera_adaln")),
                            adaln_density=camera_adaln_density(config.get("camera_adaln")))
    if nvs.camera_encoding == "token" and config.get("camera_tokens") != camera_token_spec():
        raise ValueError(f"Adapter camera tokens {config.get('camera_tokens')} do not match {camera_token_spec()}")
    if nvs.camera_encoding == "frame-token" and config.get("camera_tokens") != frame_token_spec():
        raise ValueError(f"Adapter frame tokens {config.get('camera_tokens')} do not match {frame_token_spec()}")
    if nvs.camera_encoding == "prope-branch":
        from .camera_branch import CAMERA_BRANCH_HEAD_DIM, KEY_PHASES, camera_branch_spec
        branch = config.get("camera_branch") or {}
        heads, head_dim = branch.get("heads"), branch.get("head_dim", CAMERA_BRANCH_HEAD_DIM)
        branch_rank = branch.get("rank", 0)   # 10-20 low-rank branches; full-rank ones omit the key
        branch_order = branch.get("order", 1)   # 10-20 second-order branches; first-order ones omit the key
        frame_slots = branch.get("frame_slots", 1)   # 10-23 frame slots; branches without them omit the key
        key_phases = branch.get("key_phases", "slot")   # 10-24 cross-phase keys ("all"); "slot" branches omit the key
        time_dims = branch.get("time_dims", 0)   # 10-24 time channels; branches without them omit the key
        if (type(heads) is not int or type(head_dim) is not int or type(branch_rank) is not int
                or type(frame_slots) is not int or key_phases not in KEY_PHASES or type(time_dims) is not int
                or branch != camera_branch_spec(heads, head_dim, head_dim // 2, branch_rank, branch_order,
                                                frame_slots, key_phases, time_dims)):
            raise ValueError(f"Adapter camera branch {branch} is not a supported shape")
        rank = (config.get("prope_logit") or {}).get("rank", 0)
        if ((heads, head_dim, rank, branch_rank, branch_order, frame_slots, key_phases, time_dims)
                != (getattr(nvs, "branch_heads", None), getattr(nvs, "branch_head_dim", CAMERA_BRANCH_HEAD_DIM),
                    getattr(nvs, "prope_logit_rank", 0), getattr(nvs, "branch_rank", 0),
                    getattr(nvs, "branch_order", 1), getattr(nvs, "branch_frame_slots", 1),
                    getattr(nvs, "branch_key_phases", "slot"), getattr(nvs, "branch_time_dims", 0))):
            nvs.set_camera_encoding("prope-branch", nvs.prope, branch_heads=heads, prope_logit_rank=rank,
                                    branch_head_dim=head_dim, branch_rank=branch_rank, branch_order=branch_order,
                                    branch_frame_slots=frame_slots, branch_key_phases=key_phases,
                                    branch_time_dims=time_dims)
    if config.get("camera_adaln") is not None and nvs.camera_encoding in ("token", "prope-branch"):
        nvs.set_camera_adaln(True)   # camera tokens with the camera AdaLN option
    # Adapters predating the key keep the [mask, clean context latent, rays] input projection.
    nvs.set_condition_projection(config.get("condition_projection", True))
    # Adapters predating the key put every view at temporal position zero.
    if hasattr(nvs, "set_view_time"):
        nvs.set_view_time(config.get("view_time", "zero"))
    # Adapters predating the key normalize cameras by the mean radius.
    from .cameras import DEPTH_FACTOR
    nvs.set_camera_normalization(config.get("camera_normalization", "mean-radius"),
                                 config.get("camera_depth_factor", DEPTH_FACTOR), config.get("camera_depth_reduce", "first"))
    if ((nvs.camera_encoding in ("adaln", "adaln-only") or getattr(nvs, "token_adaln", False))
            and config.get("camera_adaln") != camera_adaln_spec(nvs.adaln_knots, nvs.adaln_gates, nvs.adaln_hidden,
                                                                nvs.adaln_density)):
        raise ValueError(f"Adapter camera AdaLN {config.get('camera_adaln')} does not match "
                         f"{camera_adaln_spec(nvs.adaln_knots, nvs.adaln_gates, nvs.adaln_hidden, nvs.adaln_density)}")
    # 10-25 phase readout: built from the adapter's spec (its weights, composition included, come from the state);
    # a pipeline that held one for an earlier adapter drops it.
    if config.get("phase_readout"):
        from .phase_readout import enable_phase_readout
        enable_phase_readout(nvs.pipe.dit, config["phase_readout"])
    elif hasattr(nvs.pipe.dit, "phase_readout"):
        del nvs.pipe.dit.phase_readout
    if hasattr(nvs, "set_frame_queries"):   # 10-25 frame query rows: the adapter's setting (none if absent)
        queries = config.get("frame_queries") or {}
        if config.get("latent_camera_frame"):   # 10-26: one-slot native rows on their group's last frame
            nvs.set_latent_camera_frame(config["latent_camera_frame"])
        nvs.set_frame_queries(queries.get("pool", 0), queries.get("start", 0), queries.get("frames", (0, 1, 2, 3)),
                              embed=queries.get("embed", False), branch_only=queries.get("branch_only", False),
                              attention_only=queries.get("attention_only", False),
                              camera=queries.get("camera", False), content=queries.get("content", "latent"),
                              time_offset=queries.get("time_offset", 0.), end=queries.get("end", 0),
                              native_frame0=queries.get("native_frame0", False),
                              native_frame=queries.get("native_frame"),
                              sigma_min=queries.get("sigma_min", 0.),
                              native_checker=queries.get("native_checker", False),
                              sparse=queries.get("sparse", False), registers=queries.get("registers", 0),
                              native_branch=queries.get("native_branch", True), scope=queries.get("scope", "four"))
    elif (config.get("frame_queries") or {}).get("scope") == "all" and hasattr(nvs, "set_image_registers"):
        queries = config["frame_queries"]   # 10-27: image NVS form of registers on every frame
        nvs.set_image_registers(queries["registers"], queries.get("start", 0), queries.get("native_branch", True))
    elif config.get("frame_queries"):
        raise ValueError("Adapter uses frame query rows; load it into a video pipeline")
    configure_training(nvs, lora_rank=config["lora_rank"], lora_exclude=config.get("lora_exclude"))
    expected = {name: value for name, value in nvs.pipe.dit.named_parameters() if value.requires_grad}
    if state.keys() != expected.keys() or any(state[key].shape != value.shape for key, value in expected.items()):
        raise ValueError("Adapter must contain the complete NVS projection and matching LoRA tensors")
    with torch.no_grad():
        for key, value in expected.items():
            value.copy_(state[key])
    if not training:
        nvs.requires_grad_(False)
        nvs.eval()
    return config


def init_from_image_adapter(nvs, path, *, state=None, widen_camera_branch=False, lora_only=False):
    """Start a video adapter from a trained image NVS adapter: copy its LoRA, condition projection and camera branch.

    ``lora_only`` (10-24, frame tokens) copies only the LoRA tensors from an adapter with any camera encoding (an image
    NVS adapter, or a video adapter trained jointly on image NVS) and leaves every camera weight of the run (its camera
    token encoder) at its fresh initialization: the run starts as the source without its camera input.

    Call after ``configure_training`` with the same LoRA rank. The image adapter must match the backbone,
    LoRA targets, camera encoding and context mode; video-only parameters (``video_ray_proj``) keep their zero
    initialization. A camera branch ("prope-branch", 10-23) must have the run's transforms (``prope``), camera
    normalization and branch shape; the run may add frame slots to the same heads, and with ``widen_camera_branch``
    it may have the adapter's heads times its frame slots: every head is then copied once per slot with its output
    divided by the slot count (``widen_camera_branch_state``), so image NVS starts exactly where the adapter was.
    The source, and a widening, are recorded in the new adapter's metadata. A run's camera branch time channels (10-24,
    ``time_q`` / ``time_k``) are not in an image adapter: they keep their initialization (``time_q`` zero), so image and
    video NVS start exactly where the adapter's branch was.
    """
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        config = json.loads((handle.metadata() or {}).get("nvs_config", "{}"))
    dit = nvs.pipe.dit
    expected = dict(format=FORMAT, backbone_class=type(dit).__name__, hidden_size=dit.hidden_size,
                    lora_targets=LORA_TARGETS, lora_rank=nvs.nvs_adapter_config["lora_rank"],
                    lora_exclude=nvs.nvs_adapter_config.get("lora_exclude"))
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Initialization adapter format, backbone or LoRA rank/layers do not match this run")
    if lora_only:
        return _init_lora_only(nvs, path, config, state)
    if config.get("task", "nvs") != "nvs" or config.get("conditioning_mode", "nvs") != "nvs":
        raise ValueError("--init-adapter takes an image NVS adapter with cached-text conditioning")
    if config.get("camera_encoding", "rays") != getattr(nvs, "camera_encoding", "rays"):
        raise ValueError("Initialization adapter uses a different camera encoding")
    if config.get("context_mode", "noisy") != nvs.context_mode:
        raise ValueError(f"Initialization adapter was trained with context mode {config.get('context_mode', 'noisy')!r}")
    state = load_file(str(path)) if state is None else state
    widening = None
    if nvs.camera_encoding == "prope-branch":
        state, widening = _branch_init_state(config, nvs.nvs_adapter_config, state, widen_camera_branch)
    elif widen_camera_branch:
        raise ValueError("Only a camera branch (prope-branch) widens")
    trainable = {name: value for name, value in dit.named_parameters() if value.requires_grad}
    fresh = {name for name in trainable if name.startswith("video_ray_proj.")
             or ".camera_branch.time_q." in name or ".camera_branch.time_k." in name}
    if state.keys() != trainable.keys() - fresh or any(state[key].shape != trainable[key].shape for key in state):
        raise ValueError("Initialization adapter must hold exactly this run's LoRA and NVS projection tensors")
    with torch.no_grad():
        for key, value in state.items():
            trainable[key].copy_(value)
    stat = Path(path).stat()
    nvs.nvs_adapter_config["init_adapter"] = dict(path=str(Path(path).resolve()), size=stat.st_size,
                                                  mtime_ns=stat.st_mtime_ns)
    if widening is not None:
        nvs.nvs_adapter_config["init_adapter"]["camera_branch_widening"] = widening
    return config


def _init_lora_only(nvs, path, config, state):
    """``init_from_image_adapter(lora_only=True)``: the source's LoRA into the run, every other trainable tensor fresh."""
    if config.get("conditioning_mode", "nvs") != "nvs" or config.get("context_mode", "noisy") != nvs.context_mode:
        raise ValueError("A LoRA-only initialization takes a cached-text adapter with the run's context mode")
    if config.get("condition_projection", True) != getattr(nvs, "condition_projection", True):
        raise ValueError("A LoRA-only initialization keeps the run's condition projection choice")
    state = load_file(str(path)) if state is None else state
    trainable = {name: value for name, value in nvs.pipe.dit.named_parameters() if value.requires_grad}
    lora = {name for name in trainable if "lora_" in name}
    source = {name for name in state if "lora_" in name}
    if not lora or source != lora or any(state[key].shape != trainable[key].shape for key in lora):
        raise ValueError("Initialization adapter LoRA tensors do not match this run's")
    with torch.no_grad():
        for key in lora:
            trainable[key].copy_(state[key])
    stat = Path(path).stat()
    nvs.nvs_adapter_config["init_adapter"] = dict(path=str(Path(path).resolve()), size=stat.st_size,
                                                  mtime_ns=stat.st_mtime_ns, lora_only=True,
                                                  source_camera_encoding=config.get("camera_encoding", "rays"),
                                                  fresh=sorted(set(trainable) - lora))
    return config


def _branch_init_state(config, run, state, widen):
    """Check an initialization adapter's camera branch against the run's and widen its heads if asked; returns the
    state and the widening record (None without one)."""
    from .camera_branch import WIDENING_RULE, widen_camera_branch_state
    if config.get("prope") != run["prope"]:
        raise ValueError(f"Initialization adapter transforms {config.get('prope')} differ from the run's {run['prope']}")
    for key, default in (("camera_normalization", "mean-radius"), ("camera_depth_factor", None),
                         ("camera_depth_reduce", None)):
        if config.get(key, default) != run.get(key, default):
            raise ValueError(f"Initialization adapter {key} {config.get(key, default)!r} differs from the run's "
                             f"{run.get(key, default)!r}")
    if config.get("prope_logit") != run.get("prope_logit") or config.get("camera_adaln") != run.get("camera_adaln"):
        raise ValueError("Initialization adapter PRoPE logit or camera AdaLN layers differ from the run's")
    source, target = config.get("camera_branch") or {}, run["camera_branch"]
    # Heads and frame slots are the widening's business (below). Key phases (10-24) change only how the frames of
    # video latents meet in the keys, nothing on image NVS's one-camera rows, so an image adapter starts either kind.
    # Time channels (10-24) are the run's own, created fresh: image NVS never uses them, so the adapter has none.
    shape = lambda spec: {key: value for key, value in spec.items()
                          if key not in ("heads", "frame_slots", "key_phases", "time_dims")}
    if shape(source) != shape(target) or source.get("frame_slots", 1) != 1:
        raise ValueError(f"Initialization adapter camera branch {source} does not match the run's {target}")
    if source.get("time_dims", 0):
        raise ValueError(f"Initialization adapter camera branch {source} has time channels; a run creates its own")
    slots = target.get("frame_slots", 1)
    if source["heads"] == target["heads"]:
        if widen:
            raise ValueError("Widening needs the run's branch heads to be the adapter's times its frame slots")
        return state, None
    if not widen or target["heads"] != source["heads"] * slots:
        raise ValueError(f"Initialization adapter camera branch has {source['heads']} heads, the run {target['heads']}; "
                         f"only an explicit widening to heads x frame slots ({source['heads']} x {slots}) changes them")
    state = widen_camera_branch_state(state, heads=source["heads"], head_dim=source["head_dim"], frame_slots=slots)
    return state, dict(rule=WIDENING_RULE, from_heads=source["heads"], to_heads=target["heads"], frame_slots=slots)
