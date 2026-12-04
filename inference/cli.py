"""Command line: ``python -m inference {generate,caption,encode-caption}``.

    # 1. (optional) write a caption from the context images (Gemma-4-E4B-it: a 16 GB download, about 16 GB of GPU memory)
    python -m inference caption --spec scene.json --output scene.caption.txt
    # 2. generate; the caption is encoded first (H3 text encoder), then the generator loads
    python -m inference generate --mode image --spec scene.json --caption-file scene.caption.txt \\
        --h3 models/MiniMax-H3/FL2VA --text-encoder models/MiniMax-H3/Ref2VA \\
        --adapter models/ViewNeXt/viewnext.safetensors --output outputs/scene-image
    python -m inference generate --mode video ...   # the spec's trajectory, 768 x 768, flow shift 12
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def _caption_text(args, scene):
    if args.caption is not None:
        return args.caption
    if args.caption_file is not None:
        return Path(args.caption_file).read_text().strip()
    return scene.caption


def generate(args, parser):
    from .model import NVSModel, VIDEO_SHIFT, set_attention
    set_attention(args.attention)   # before diffsynth is imported
    from . import captions, near_depth
    from .scene import load_scene
    scene = load_scene(args.spec, args.images)
    if args.mode == "image" and not scene.targets:
        parser.error("image mode needs target cameras ('targets' in the spec, or the .npz cameras after the contexts)")
    if args.mode == "video" and not scene.trajectory:
        parser.error("video mode needs a 'trajectory' in the spec (or the .npz cameras after the contexts)")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    # Near depths: explicit values, else estimated (inference/near_depth.py says how).
    if args.near_depth:
        if len(args.near_depth) not in (1, len(scene.contexts)):
            parser.error("--near-depth takes one value, or one per context")
        for i, view in enumerate(scene.contexts):
            view.near_depth = args.near_depth[min(i, len(args.near_depth) - 1)]
    others = list(scene.targets) + list(scene.trajectory)   # every camera of the spec, so both modes get one scale
    points = near_depth.load_points(args.points) if args.points else None
    depths, rules = near_depth.estimate(scene.contexts, others, points=points, use_sift=not args.no_sift)
    print("near depth per context:", ", ".join(f"{d:.4g} ({r})" for d, r in zip(depths, rules)), flush=True)

    # Caption embedding before the generator. The text encoder (66 GB) and the DiT (62 GB) do not fit one GPU
    # together, so the caption is encoded in a child process, whose exit returns all of its GPU memory.
    if args.caption_embedding:
        embedding_path = Path(args.caption_embedding)
        caption = None
    else:
        caption = _caption_text(args, scene)
        if caption is None:
            parser.error("give --caption, --caption-file, --caption-embedding or a 'caption' in the spec "
                         "(the models were trained with captions; pass --caption ' ' to force a blank prompt)")
        if not args.text_encoder:
            parser.error("encoding a caption needs --text-encoder (the H3 Ref2VA folder), or pass --caption-embedding")
        (output / "caption.txt").write_text(caption + "\n")
        embedding_path = output / "caption.pt"
        started = time.monotonic()
        subprocess.run([sys.executable, "-m", "inference", "encode-caption", "--caption-file", str(output / "caption.txt"),
                        "--text-encoder", str(args.text_encoder), "--output", str(embedding_path),
                        "--device", args.device], check=True)
        print(f"caption encoded in {time.monotonic() - started:.0f}s; reuse it with --caption-embedding {embedding_path}",
              flush=True)
    embedding = captions.load_embedding(embedding_path)

    started = time.monotonic()
    model = NVSModel.load(args.h3, args.adapter, mode=args.mode, device=args.device, attention=args.attention)
    print(f"model loaded in {time.monotonic() - started:.0f}s (adapter {args.adapter})", flush=True)
    started = time.monotonic()
    size = dict(width=args.width, height=args.height) if args.width and args.height else {}
    if args.mode == "image":
        frames = model.generate_views(scene.contexts, scene.targets, embedding, depths, steps=args.steps,
                                      seed=args.seed, shift=args.shift, targets_per_call=args.targets_per_call, **size)
        for i, frame in enumerate(frames):
            frame.save(output / f"target-{i:03d}.png")
    else:
        frames = model.generate_video(scene.contexts, scene.trajectory, embedding, depths, size=args.size, **size,
                                      steps=args.steps, seed=args.seed,
                                      shift=VIDEO_SHIFT if args.shift is None else args.shift, chunk=args.chunk)
        (output / "frames").mkdir(exist_ok=True)
        for i, frame in enumerate(frames):
            frame.save(output / "frames" / f"{i:04d}.png")
        try:
            import imageio.v2 as imageio
            import numpy as np
            imageio.mimsave(str(output / "video.mp4"), [np.asarray(f) for f in frames], fps=scene.fps,
                            codec="libx264", quality=8, macro_block_size=16)
        except Exception as error:   # noqa: BLE001 - frames are saved either way
            print(f"WARNING could not write video.mp4 ({error}); frames are in {output / 'frames'}", flush=True)
    seconds = time.monotonic() - started
    record = dict(mode=args.mode, adapter=str(args.adapter), steps=args.steps, seed=args.seed,
                  shift=args.shift if args.mode == "image" or args.shift is not None else VIDEO_SHIFT,
                  near_depths=depths, near_depth_rules=rules, caption=caption,
                  caption_embedding=str(args.caption_embedding) if args.caption_embedding else None,
                  frames=len(frames),
                  seconds=round(seconds, 1))
    (output / "generation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {len(frames)} frame(s) to {output} in {seconds:.0f}s", flush=True)


def caption(args, parser):
    from .captions import write_caption
    from .scene import load_scene
    scene = load_scene(args.spec, args.images)
    text = write_caption([v.image for v in scene.contexts], model=args.model, device=args.device)
    Path(args.output).write_text(text + "\n")
    print(text)


def encode_caption(args, parser):
    import torch
    from .captions import encode
    text = args.caption if args.caption is not None else Path(args.caption_file).read_text().strip()
    embedding, = encode([text], args.text_encoder, device=args.device)
    torch.save(embedding, args.output)
    print(f"saved {tuple(embedding.shape)} to {args.output}")


def parser():
    result = argparse.ArgumentParser(prog="python -m inference", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = result.add_subparsers(dest="command", required=True)

    run = commands.add_parser("generate", help="novel views (image mode) or a trajectory video (video mode)")
    run.add_argument("--mode", choices=("image", "video"), required=True)
    run.add_argument("--spec", required=True, help="scene JSON (see inference/scene.py), or an .npz with --images")
    run.add_argument("--images", nargs="+", help="context images, with an .npz --spec")
    run.add_argument("--h3", required=True, help="MiniMax-H3 FL2VA folder (transformer/, video_vae/source/)")
    run.add_argument("--adapter", required=True, help="adapter .safetensors (e.g. viewnext.safetensors)")
    run.add_argument("--output", required=True)
    text = run.add_argument_group("caption (one of; default: the spec's 'caption')")
    text.add_argument("--caption", help="scene description of the context images")
    text.add_argument("--caption-file")
    text.add_argument("--caption-embedding", help="a saved [tokens, 5120] embedding (.pt); skips the text encoder")
    run.add_argument("--text-encoder", help="MiniMax-H3 Ref2VA folder (text_encoder/, processor/); the encoded caption "
                                            "is saved as OUTPUT/caption.pt for --caption-embedding")
    depth = run.add_argument_group("scale (see inference/near_depth.py)")
    depth.add_argument("--near-depth", type=float, nargs="+",
                       help="median scene depth seen by each context camera, in pose units (one value, or one each)")
    depth.add_argument("--points", help="world points (.npy [N,3], .npz 'points', or text x y z) to measure it from")
    depth.add_argument("--no-sift", action="store_true", help="do not triangulate SIFT points between the contexts")
    run.add_argument("--steps", type=int, default=50, help="sampling steps (50; 6 for the distilled 6-step student)")
    run.add_argument("--shift", type=float, default=None,
                     help="flow shift (default: the scheduler's for image mode, 12 for video mode)")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--width", type=int, help="canvas width (image mode default: short side 768 at the input's aspect; video mode default: --size square)")
    run.add_argument("--height", type=int)
    run.add_argument("--targets-per-call", type=int, default=1,
                     help="image mode: targets denoised jointly per call (1, as evaluated; contexts + targets <= 21)")
    run.add_argument("--size", type=int, default=768, help="video mode: square frame size when --width/--height are not given (768, as trained)")
    run.add_argument("--chunk", type=int, default=39, help="video mode: frames per clip, 17n + 5 (39, as evaluated)")
    run.add_argument("--attention", choices=("auto", "sdpa"), default="auto")
    run.add_argument("--device", default="cuda")
    run.set_defaults(handler=generate)

    cap = commands.add_parser("caption", help="write a training-style caption of the context images")
    cap.add_argument("--spec", required=True)
    cap.add_argument("--images", nargs="+")
    cap.add_argument("--output", required=True)
    cap.add_argument("--model", default="google/gemma-4-E4B-it")
    cap.add_argument("--device", default="cuda")
    cap.set_defaults(handler=caption)

    enc = commands.add_parser("encode-caption", help="encode a caption into a reusable embedding (.pt)")
    group = enc.add_mutually_exclusive_group(required=True)
    group.add_argument("--caption")
    group.add_argument("--caption-file")
    enc.add_argument("--text-encoder", required=True, help="MiniMax-H3 Ref2VA folder (text_encoder/, processor/)")
    enc.add_argument("--output", required=True)
    enc.add_argument("--device", default="cuda")
    enc.set_defaults(handler=encode_caption)
    return result


def main(argv=None):
    arg_parser = parser()
    args = arg_parser.parse_args(argv)
    if getattr(args, "steps", 1) < 1:
        arg_parser.error("--steps must be positive")
    if args.command == "generate" and (args.chunk < 5 or (args.chunk - 5) % 17):
        arg_parser.error("--chunk must be 17n + 5 (22, 39, 56)")
    if (getattr(args, "width", None) is None) != (getattr(args, "height", None) is None):
        arg_parser.error("give both --width and --height, or neither")
    if getattr(args, "width", None) and (args.width % 32 or args.height % 32):
        arg_parser.error("--width and --height must be multiples of 32")
    if getattr(args, "size", 768) % 32:
        arg_parser.error("--size must be a multiple of 32")
    args.handler(args, arg_parser)


if __name__ == "__main__":
    sys.exit(main())
