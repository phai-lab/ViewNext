"""Near depth of the context cameras: the scale unit of depth-normalized adapters.

The released adapters express camera translations in units of 2 x the contexts' near depth (``camera_normalization:
depth``, ``camera_depth_reduce: geomean``): a context's near depth is the median depth, in pose units, of the scene it
sees. Training labelled it with monocular depth calibrated by SIFT triangulation; that labeller is not part of this
release. Here each context takes the first rule that applies:

1. ``explicit``: a value given by the user (spec ``near_depth`` or ``--near-depth``);
2. ``points``: the median depth of user-supplied 3D points (e.g. a COLMAP/SfM point cloud) that the camera sees,
   when at least 50 are in view;
3. ``sift``: the same median over SIFT points triangulated between the context images with the given cameras
   (several contexts, needs ``opencv-python-headless``);
4. ``axes``: the axial depth of the least-squares meeting point of every camera's optical axis (contexts, targets and
   trajectory). This suits orbits around an object; for forward motion it is a weak guess, and it depends on which
   cameras the spec lists.

Rules 2-4 are the ``center`` rule of the lab's trajectory evaluation (``benchmarks/atlas_orbit/geometry.py``). They
approximate, but do not reproduce, the training labels; pass explicit values when you have metric depth.
"""

import math

import numpy as np

MIN_POINTS = 50


def meeting_point(c2w):
    """Least-squares point closest to every optical axis (OpenCV: the camera's +z)."""
    A, b = np.zeros((3, 3)), np.zeros(3)
    for pose in c2w:
        origin, direction = pose[:3, 3], pose[:3, 2] / np.linalg.norm(pose[:3, 2])
        projector = np.eye(3) - np.outer(direction, direction)
        A += projector
        b += projector @ origin
    return np.linalg.lstsq(A, b, rcond=None)[0]


def axial_depth(point, c2w):
    """Depth of ``point`` along the camera's optical axis (its distance if it lies nearly beside or behind it)."""
    offset = point - c2w[:3, 3]
    axial = float(offset @ (c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])))
    distance = float(np.linalg.norm(offset))
    return axial if axial > 0.05 * distance else distance


def median_depth(points, c2w, K, size):
    """Median camera-space depth of the points inside the image, and how many there are."""
    w2c = np.linalg.inv(c2w)
    q = points @ w2c[:3, :3].T + w2c[:3, 3]
    z = q[:, 2]
    keep = z > 1e-6
    uv = q[keep] @ K.T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    inside = (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1])
    depths = z[keep][inside]
    return (float(np.median(depths)), int(len(depths))) if len(depths) else (None, 0)


def triangulate(views, features=4000):
    """SIFT points between every pair of context views, triangulated with their cameras (reprojection < 2 px)."""
    import cv2
    sift = cv2.SIFT_create(features)
    detections = [sift.detectAndCompute(cv2.cvtColor(np.asarray(v.image), cv2.COLOR_RGB2GRAY), None) for v in views]
    matcher, out = cv2.BFMatcher(), []
    for i in range(len(views)):
        for j in range(i + 1, len(views)):
            (ki, di), (kj, dj) = detections[i], detections[j]
            if di is None or dj is None or len(di) < 2 or len(dj) < 2:
                continue
            good = [m for m, n in matcher.knnMatch(di, dj, k=2) if m.distance < 0.75 * n.distance]
            if len(good) < 8:
                continue
            pi = np.float64([ki[m.queryIdx].pt for m in good]).T
            pj = np.float64([kj[m.trainIdx].pt for m in good]).T
            Pi = views[i].K @ np.linalg.inv(views[i].c2w)[:3]
            Pj = views[j].K @ np.linalg.inv(views[j].c2w)[:3]
            X = cv2.triangulatePoints(Pi, Pj, pi, pj)
            X = (X[:3] / X[3]).T
            ok = np.ones(len(X), bool)
            for P, p in ((Pi, pi), (Pj, pj)):
                q = P @ np.c_[X, np.ones(len(X))].T
                ok &= (q[2] > 0) & (np.linalg.norm(q[:2] / q[2] - p, axis=0) < 2.0)
            out.append(X[ok])
    return np.concatenate(out) if out else np.zeros((0, 3))


def estimate(contexts, others=(), points=None, use_sift=True, log=print):
    """Per-context near depths (pose units) and the rule each one came from.

    ``contexts``: ``inference.scene.View`` objects at their original image size (``image`` set for SIFT);
    ``others``: target/trajectory views, used only by the ``axes`` rule; ``points``: optional [N, 3] world points.
    """
    depths, rules = [], []
    sift_points = None
    center = None
    for index, view in enumerate(contexts):
        if view.near_depth is not None:
            depths.append(float(view.near_depth)); rules.append("explicit")
            continue
        found = None
        if points is not None and len(points) >= MIN_POINTS:
            depth, count = median_depth(points, view.c2w, view.K, view.size)
            if depth is not None and count >= MIN_POINTS:
                found = (depth, "points")
        if found is None and use_sift and len(contexts) > 1 and all(v.image is not None for v in contexts):
            if sift_points is None:
                try:
                    sift_points = triangulate(contexts)
                except ImportError:
                    log("near depth: opencv is not installed; skipping SIFT triangulation")
                    sift_points = np.zeros((0, 3))
            if len(sift_points) >= MIN_POINTS:
                depth, count = median_depth(sift_points, view.c2w, view.K, view.size)
                if depth is not None and count >= MIN_POINTS:
                    found = (depth, "sift")
        if found is None:
            if center is None:
                center = meeting_point(np.stack([v.c2w for v in list(contexts) + list(others)]))
            found = (axial_depth(center, view.c2w), "axes")
        depths.append(found[0]); rules.append(found[1])
    for depth in depths:
        if not (math.isfinite(depth) and depth > 0):
            raise ValueError(f"Invalid near depth {depth}; pass --near-depth explicitly")
    return depths, rules


def load_points(path):
    """[N, 3] world points from a .npy/.npz (key 'points') or a whitespace text file (x y z per row)."""
    from pathlib import Path
    path = Path(path)
    if path.suffix == ".npy":
        points = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            points = data["points"]
    else:
        points = np.loadtxt(path, usecols=(0, 1, 2))
    points = np.asarray(points, dtype=np.float64).reshape(-1, points.shape[-1])[:, :3]
    return points[np.isfinite(points).all(axis=1)]
