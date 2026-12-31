from __future__ import annotations
from .artifact_paths import result_path
import argparse
import hashlib
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .augmentations import augment_hsi_patches
from .data_read import load_full_scene, load_offline_pchip_valid_mask, validate_dataset_files
from .models_hsi_jepa import IJepaHSI, MaskCfg, ModelInputCfg
from .sampling import MixedDatasetLoader, StatefulRandomSampler
from .training import _compute_task_grads, pairwise_grad_cos, sbgr_merge

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_datasets(value: str) -> list[str]:
    datasets = [part.strip() for part in value.split(",") if part.strip()]
    if not datasets:
        raise ValueError("--datasets must contain at least one dataset")
    if len(set(datasets)) != len(datasets):
        raise ValueError(f"--datasets contains duplicates: {datasets}")
    return datasets


def parse_epoch_set(value: str) -> set[int]:
    return {int(part.strip()) for part in value.split(",") if part.strip()}


class FullScenePatchDataset(Dataset):
    """Deterministic auto-K spatial window pool for one full HSI scene."""

    def __init__(self, scene_hwc: np.ndarray, windowsize: int, stride: int,
                 pad_mode: str, offset_y: int, offset_x: int):
        if scene_hwc.ndim != 3:
            raise ValueError(f"Expected HWC scene, got {scene_hwc.shape}")
        self.ws = int(windowsize)
        self.stride = int(stride)
        height, width, self.channels = scene_hwc.shape
        pad = self.ws // 2
        mode = "reflect" if pad_mode == "reflect" else "constant"
        self.scene = np.pad(scene_hwc, ((pad, pad), (pad, pad), (0, 0)), mode=mode).astype(np.float32)
        ys = range(int(offset_y) % self.stride, height, self.stride)
        xs = range(int(offset_x) % self.stride, width, self.stride)
        self.centers = [(y, x) for y in ys for x in xs]

    def __len__(self) -> int:
        return len(self.centers)

    def __getitem__(self, index: int) -> torch.Tensor:
        y, x = self.centers[index]
        patch = self.scene[y:y + self.ws, x:x + self.ws]
        return torch.from_numpy(np.transpose(patch, (2, 0, 1))).float()


class CenterDataset(Dataset):
    def __init__(self, centers: list[tuple[int, int]]):
        self.centers = centers

    def __len__(self) -> int:
        return len(self.centers)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor(self.centers[index], dtype=torch.long)


def extract_gpu_patches(scene_chw: torch.Tensor, centers_yx: torch.Tensor, windowsize: int) -> torch.Tensor:
    if centers_yx.ndim != 2 or centers_yx.size(1) != 2:
        raise ValueError(f"Expected centers with shape (B,2), got {tuple(centers_yx.shape)}")
    pad = int(windowsize) // 2
    centers_yx = centers_yx.to(scene_chw.device)
    ys, xs = centers_yx[:, 0] + pad, centers_yx[:, 1] + pad
    delta = torch.arange(-pad, pad + 1, device=scene_chw.device)
    yy = ys[:, None, None] + delta[None, :, None]
    xx = xs[:, None, None] + delta[None, None, :]
    return scene_chw.permute(1, 2, 0)[yy, xx].permute(0, 3, 1, 2).contiguous()


def build_window_pool(scene: np.ndarray, dataset: str, args: argparse.Namespace) -> FullScenePatchDataset:
    height, width, _ = scene.shape
    target = int(args.num_windows_per_dataset)
    stride = max(1, int(math.ceil(math.sqrt(height * width / float(target)))))
    ds_hash = int(hashlib.md5(dataset.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(args.seed + ds_hash)
    offset_y = int(rng.randint(stride)) if stride > 1 else 0
    offset_x = int(rng.randint(stride)) if stride > 1 else 0
    pool = FullScenePatchDataset(scene, args.windowsize, stride, args.scene_pad, offset_y, offset_x)
    if len(pool) > target:
        keep = rng.permutation(len(pool))[:target]
        pool.centers = [pool.centers[index] for index in keep.tolist()]
    elif len(pool) < target:
        extra_stride = max(1, stride // 2)
        extra = FullScenePatchDataset(
            scene,
            args.windowsize,
            extra_stride,
            args.scene_pad,
            int(rng.randint(extra_stride)) if extra_stride > 1 else 0,
            int(rng.randint(extra_stride)) if extra_stride > 1 else 0,
        )
        existing = set(pool.centers)
        candidates = [center for center in extra.centers if center not in existing]
        if candidates:
            take = min(target - len(pool), len(candidates))
            selected = rng.choice(len(candidates), size=take, replace=False)
            pool.centers.extend(candidates[index] for index in selected.tolist())
    print(
        f"[data] {dataset}: scene={height}x{width}, stride={stride}, "
        f"offset=({offset_y},{offset_x}), windows={len(pool)}"
    )
    return pool


def validate_args(args: argparse.Namespace, datasets: list[str]) -> None:
    if not args.unsup_full_scene:
        raise ValueError("The release path requires --unsup_full_scene")
    if not args.use_offline_pchip:
        raise ValueError("The release path requires --use_offline_pchip")
    if not args.use_sbgr:
        raise ValueError("The release path requires --use_sbgr")
    if args.num_windows_per_dataset <= 0:
        raise ValueError("--num_windows_per_dataset must be positive")
    if args.batch_size < len(datasets):
        raise ValueError("--batch_size must be at least the number of datasets")
    if args.windowsize % args.vit_patch_size:
        raise ValueError("--windowsize must be divisible by --vit_patch_size")
    if not 0.0 < args.mask_ratio < 1.0:
        raise ValueError("--mask_ratio must be between 0 and 1")
    if args.restart_t0 <= 0 or args.restart_t_mult <= 0:
        raise ValueError("Restart schedule periods must be positive")

