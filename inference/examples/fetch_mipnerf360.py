"""Fetch a small calibrated example from the public Mip-NeRF 360 release and write a scene spec for both modes.

Only the needed members of the official archive are read, with HTTP range requests (about 35 MB, not the 12 GB zip):
COLMAP's cameras.bin/images.bin/points3D.bin of one scene and a handful of its `images_4` photos. Each context gets
an explicit `near_depth` (the scene scale): the median depth of the COLMAP points it sees.

    python inference/examples/fetch_mipnerf360.py --output examples-data/bicycle

writes `scene.json` with three contexts around the middle of the capture, two held-out targets (image mode; their
real photos are saved as `reference-*.jpg` for comparison) and a 39-frame camera path for video mode. The photos stay
subject to the dataset's own terms.

The path is interpolated (rotations slerped, positions linear) between context cameras, by default from context 1 to
context 0: about 32 degrees and 3 scene units in 38 steps, under 1 degree per frame. Video mode needs smooth paths of
roughly 1-2 degrees per frame; the capture's file order is not a smooth path (neighbouring files are ~27 degrees
apart in this scene). The interpolated frames have no real photos, so no references are saved for them.
"""

import argparse
import io
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import numpy as np
from PIL import Image

ARCHIVE = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"


def byte_range(url, start, size):
    if size == 0:
        return b""
    end = start + size - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                payload = response.read(size + 1)
                if response.status != 206 or len(payload) != size:
                    raise OSError("unexpected range response")
                return payload
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


class RemoteArchive(io.RawIOBase):
    """A seekable read-only view of a remote zip, so ZipFile reads only the central directory and chosen members."""

    def __init__(self, url):
        self.url, self.position = url, 0
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        payload = byte_range(self.url, self.position, max(0, size))
        self.position += len(payload)
        return payload


def member(url, info):
    """One zip member's bytes, checked against its CRC32."""
    header = byte_range(url, info.header_offset, 30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError("invalid zip member header")
    name_size, extra_size = struct.unpack_from("<HH", header, 26)
    payload = byte_range(url, info.header_offset + 30 + name_size + extra_size, info.compress_size)
    if info.compress_type == ZIP_DEFLATED:
        payload = zlib.decompress(payload, -15)
    elif info.compress_type != ZIP_STORED:
        raise ValueError("unsupported zip compression")
    if len(payload) != info.file_size or zlib.crc32(payload) & 0xffffffff != info.CRC:
        raise ValueError(f"CRC mismatch: {info.filename}")
    return payload


def _unpack(stream, fmt):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, stream.read(size))


def read_cameras(data):
    """COLMAP cameras.bin: {id: (model id, (w, h), params)}."""
    sizes = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}
    stream, cameras = io.BytesIO(data), {}
    count, = _unpack(stream, "Q")
    for _ in range(count):
        camera_id, model, width, height = _unpack(stream, "iiQQ")
        cameras[camera_id] = (model, (width, height), _unpack(stream, "d" * sizes[model]))
    return cameras


def read_images(data):
    """COLMAP images.bin: {name: (camera id, OpenCV c2w)}."""
    stream, images = io.BytesIO(data), {}
    count, = _unpack(stream, "Q")
    for _ in range(count):
        values = _unpack(stream, "i7di")
        name = bytearray()
        while (char := stream.read(1)) != b"\0":
            name.extend(char)
        w, x, y, z = np.asarray(values[1:5]) / np.linalg.norm(values[1:5])
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        c2w = np.eye(4)
        c2w[:3, :3], c2w[:3, 3] = R.T, -R.T @ np.asarray(values[5:8])
        images[name.decode()] = (values[-1], c2w)
        points, = _unpack(stream, "Q")
        stream.seek(points * 24, 1)
    return images


def read_points(data):
    """COLMAP points3D.bin: [N, 3] world points (tracks skipped)."""
    stream, points = io.BytesIO(data), []
    count, = _unpack(stream, "Q")
    for _ in range(count):
        values = _unpack(stream, "QdddBBBd")
        points.append(values[1:4])
        track, = _unpack(stream, "Q")
        stream.seek(track * 8, 1)
    return np.asarray(points, dtype=np.float64)


def median_depth(points, c2w, K, size, minimum=50):
    """Median camera-space depth of the points inside the image (inference.near_depth's ``points`` rule)."""
    w2c = np.linalg.inv(np.asarray(c2w))
    q = points @ w2c[:3, :3].T + w2c[:3, 3]
    q = q[q[:, 2] > 1e-6]
    uv = q @ np.asarray(K).T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    depths = q[(u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1]), 2]
    return float(np.median(depths)) if len(depths) >= minimum else None


def quaternion(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0., 1. + np.trace(R))) / 2
    x = np.copysign(np.sqrt(max(0., 1. + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0., 1. - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0., 1. - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def slerp(q0, q1, t):
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)


def interpolate(keys, frames):
    """``frames`` c2w poses through the key poses, spread evenly (slerp + lerp, as diffsynth.nvs.video does)."""
    keys = np.asarray(keys, dtype=np.float64)
    at = np.linspace(0, frames - 1, len(keys))
    quats = [quaternion(k[:3, :3]) for k in keys]
    out = np.tile(np.eye(4), (frames, 1, 1))
    for frame in range(frames):
        i = min(int(np.searchsorted(at, frame, side="right")) - 1, len(keys) - 2)
        t = (frame - at[i]) / (at[i + 1] - at[i])
        out[frame, :3, :3] = rotation(slerp(quats[i], quats[i + 1], t))
        out[frame, :3, 3] = (1 - t) * keys[i, :3, 3] + t * keys[i + 1, :3, 3]
    return out


def step_stats(poses):
    """Per-frame rotation (degrees) and camera-centre step between consecutive poses."""
    poses = np.asarray(poses, dtype=np.float64)
    turns = [np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
             for a, b in zip(poses, poses[1:])]
    steps = [float(np.linalg.norm(b[:3, 3] - a[:3, 3])) for a, b in zip(poses, poses[1:])]
    return dict(rotation_median=float(np.median(turns)), rotation_max=float(max(turns)), rotation_total=float(sum(turns)),
                step_median=float(np.median(steps)), step_max=float(max(steps)), length=float(sum(steps)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="bicycle")
    parser.add_argument("--context-offsets", type=int, nargs="+", default=[-6, 0, 6],
                        help="context frames, relative to the middle photo of the capture")
    parser.add_argument("--target-offsets", type=int, nargs="+", default=[3, -3], help="held-out image-mode targets")
    parser.add_argument("--trajectory", type=int, default=39, help="video-mode frames (17n + 5)")
    parser.add_argument("--trajectory-keys", type=int, nargs="+", default=[1, 0],
                        help="contexts the path passes through, in order (evenly spaced keyframes; default 1 -> 0)")
    args = parser.parse_args()
    if len(args.trajectory_keys) < 2 or not all(0 <= k < len(args.context_offsets) for k in args.trajectory_keys):
        parser.error("--trajectory-keys needs two or more context indices")
    if args.trajectory < len(args.trajectory_keys):
        parser.error("--trajectory needs at least one frame per key")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with RemoteArchive(ARCHIVE) as remote, ZipFile(remote) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        cameras = read_cameras(member(ARCHIVE, infos[f"{args.scene}/sparse/0/cameras.bin"]))
        posed = read_images(member(ARCHIVE, infos[f"{args.scene}/sparse/0/images.bin"]))
        points = read_points(member(ARCHIVE, infos[f"{args.scene}/sparse/0/points3D.bin"]))
        names = sorted(posed)
        middle = len(names) // 2

        def view(offset, save_as=None):
            name = names[middle + offset]
            camera_id, c2w = posed[name]
            model, (w, h), params = cameras[camera_id]
            if model not in (0, 1):   # SIMPLE_PINHOLE, PINHOLE
                print(f"WARNING {name}: COLMAP camera model {model} has distortion; it is ignored here")
            fx, fy, cx, cy = (params[0], params[0], params[1], params[2]) if model in (0, 2, 3) else params[:4]
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            entry = dict(c2w=c2w.tolist())
            if save_as is not None:
                data = member(ARCHIVE, infos[f"{args.scene}/images_4/{name}"])
                (out / save_as).write_bytes(data)   # the original JPEG, not re-encoded
                image = Image.open(io.BytesIO(data))
                scale = np.array([[image.size[0] / w], [image.size[1] / h], [1.]])
                entry.update(K=(K * scale).tolist(), size=list(image.size), source=name)
            return entry, (w, h), K

        contexts, sizes = [], []
        for i, offset in enumerate(args.context_offsets):
            entry, _, _ = view(offset, f"context-{i}.jpg")
            context = dict(image=f"context-{i}.jpg", c2w=entry["c2w"], K=entry["K"])
            depth = median_depth(points, entry["c2w"], entry["K"], entry["size"])
            if depth is not None:   # the scene scale, measured on the reconstruction (inference/near_depth.py)
                context["near_depth"] = round(depth, 4)
            contexts.append(context)
            sizes.append(entry["size"])
        targets = []
        for i, offset in enumerate(args.target_offsets):
            entry, _, _ = view(offset, f"reference-{i}.jpg")
            targets.append(dict(c2w=entry["c2w"], K=entry["K"], size=entry["size"], reference=f"reference-{i}.jpg"))
    trajectory = interpolate([contexts[i]["c2w"] for i in args.trajectory_keys], args.trajectory)
    stats = step_stats(trajectory)
    spacing = [float(np.linalg.norm(np.subtract(a["c2w"], b["c2w"])[:3, 3]))
               for i, a in enumerate(contexts) for b in contexts[i + 1:]]
    print("trajectory: per-frame rotation median {rotation_median:.2f} max {rotation_max:.2f} total {rotation_total:.1f} "
          "deg; per-frame step median {step_median:.3f} max {step_max:.3f}, length {length:.2f}".format(**stats),
          f"(context spacing {min(spacing):.2f}-{max(spacing):.2f})")
    if stats["rotation_max"] > 2 or stats["rotation_total"] > 90:
        print("WARNING video mode is meant for smooth paths of about 1-2 degrees per frame")
    trajectory = [pose.tolist() for pose in trajectory]
    spec = dict(convention="opencv", source=f"{ARCHIVE} ({args.scene}, images_4)",
                near_depth_source="median depth of the scene's COLMAP points seen by each context camera",
                contexts=contexts, targets=targets,
                trajectory=trajectory, trajectory_keys=[f"context-{i}" for i in args.trajectory_keys],
                trajectory_K=contexts[args.trajectory_keys[0]]["K"],
                trajectory_size=sizes[args.trajectory_keys[0]], fps=10)
    (out / "scene.json").write_text(json.dumps(spec, indent=1) + "\n")
    print("context near depths (median depth of the COLMAP points in view):",
          [c.get("near_depth") for c in contexts])
    print(f"wrote {out / 'scene.json'}: {len(contexts)} contexts, {len(targets)} targets, {len(trajectory)} frames")


if __name__ == "__main__":
    main()
