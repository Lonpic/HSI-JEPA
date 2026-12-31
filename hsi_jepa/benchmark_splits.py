"""Reconstruct the manuscript's label splits in original (row, column) coordinates."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from .common import fixed_split

DATA = Path(__file__).resolve().parents[1] / "data"


def coordinates(scene, gt, sampling, split, labels):
    if split not in range(5) or labels not in (5, 10, 15, 20):
        raise ValueError("Expected split 0–4 and a label budget of 5, 10, 15 or 20")
    meta = json.loads((DATA / "benchmark_splits.json").read_text(encoding="utf-8"))
    info = meta["scenes"].get(scene)
    if info is None:
        raise ValueError(f"No benchmark for {scene}")
    digest = hashlib.sha256(np.asarray(gt, dtype="<i8", order="C").tobytes()).hexdigest()
    if list(gt.shape) != info["shape"] or digest != info["label_sha256"]:
        raise ValueError(f"Label map differs from the benchmark for {scene}")
    path = DATA / "benchmark_splits.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["coordinates_sha256"]:
        raise ValueError("Coordinate archive checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        prefix = f"{scene}_s{split}_"
        if sampling == "disjoint":
            if labels != 20 or "spatial_counts" not in info:
                raise ValueError("Disjoint sampling requires a covered scene and 20 labels per class")
            return {"train": archive[prefix + "train"].astype(np.int64),
                    "val": archive[prefix + "val"].astype(np.int64),
                    "test": archive[scene + "_test"].astype(np.int64)}
        if sampling != "random":
            raise ValueError(f"Unknown sampling protocol {sampling}")
        parts = fixed_split(gt, split)
        if labels < 20:
            # Keep the 20-label validation and test centers unchanged at every budget.
            order = archive[prefix + "order"]
            parts["train"] = order[:, :labels].reshape(-1, 2).astype(np.int64)
        return parts


def spatial_scale(padded, gt_shape, xy):
    """Fit percentiles on the union of training windows in the unpadded scene."""
    centers = np.zeros(gt_shape, dtype=bool)
    centers[tuple(xy["train"].T)] = True
    fit = maximum_filter(centers, size=27, mode="constant", cval=0)
    centers[tuple(xy["val"].T)] = True
    # Two 27x27 windows intersect if center separation is <=26 on both axes.
    forbidden = maximum_filter(centers, size=53, mode="constant", cval=0)
    if forbidden[tuple(xy["test"].T)].any():
        raise ValueError("Training or validation windows overlap test windows")
    lo, hi = np.percentile(padded[13:-13, 13:-13][fit], [1, 99], axis=0).astype(np.float32)
    hi = np.maximum(hi, lo + 1e-8)
    return ((np.clip(padded, lo, hi) - lo) / (hi - lo + 1e-8)).astype(np.float32, copy=False)


def benchmark_data(scene, gt, image, sampling, split, labels, window, val_num):
    """Adapt fixed coordinates to the original training and evaluation interfaces."""
    if window != 27 or val_num != 100:
        raise ValueError("The archived coordinates require 27x27 windows and the original validation rule")
    xy = coordinates(scene, gt, sampling, split, labels)
    if sampling == "disjoint":
        image = spatial_scale(image, gt.shape, xy)
    else:
        from .data_read import normalize_hsi_cube
        image = normalize_hsi_cube(image)
    classes = int(gt.max())
    y = {k: gt[tuple(points.T)].astype(np.int64) - 1 for k, points in xy.items()}
    counts = {k: np.bincount(v, minlength=classes) for k, v in y.items()}
    # The evaluator expects per-class arrays ordered train, validation, test.
    padded = {k: points + window // 2 for k, points in xy.items()}
    ordered = [np.concatenate([padded[k][y[k] == i] for k in ("train", "val", "test")])
               for i in range(classes)]

    def patches(part):
        return np.stack([image[r:r+window, c:c+window] for r, c in xy[part]])

    return (patches("train"), y["train"], patches("val"), y["val"], counts["train"], counts["val"],
            padded["train"], padded["val"], ordered, image, np.pad(gt, window // 2), sum(map(len, xy.values())))
