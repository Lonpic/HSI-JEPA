"""Dataset loading utilities for the HSI-JEPA release.

Only the data paths used by the paper reproduction are supported.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import scipy.io as sio


DATASET_SPECS: dict[str, tuple[str, str, str, str]] = {
    "indian": ("Indian", "Indian_pines_corrected.mat", "Indian_pines_gt.mat", "Indian"),
    "longkou": ("WHU-Hi-LongKou", "WHU_Hi_LongKou.mat", "WHU_Hi_LongKou_gt.mat", "LongKou"),
    "hanchuan": ("WHU-Hi-HanChuan", "WHU_Hi_HanChuan.mat", "WHU_Hi_HanChuan_gt.mat", "HanChuan"),
    "berlin": ("Berlin", "data_HS_LR.mat", "Berlin_groundtruth.mat", "Berlin"),
    "houston13": ("Houston", "CASI.mat", "CASI_gnd_flag.mat", "Houston13"),
    "botswana": ("Botswana", "Botswana.mat", "Botswana_gt.mat", "Botswana"),
    "honghu": ("WHU-Hi-HongHu", "WHU_Hi_HongHu.mat", "WHU_Hi_HongHu_gt.mat", "HongHu"),
    "loukia": ("Loukia", "Loukia.mat", "Loukia_GT.mat", "Loukia"),
    "dioni": ("Dioni", "Dioni.mat", "Dioni_GT.mat", "Dioni"),
    "salinas": ("Salinas", "Salinas_corrected.mat", "Salinas_gt.mat", "Salinas"),
    "ksc": ("KSC", "KSC.mat", "KSC_gt.mat", "KSC"),
    "washingtondcmall": ("Washington DC", "raw.mat", "labels.mat", "WashingtonDCMall"),
}

DATASET_ALIASES: dict[str, str] = {
    "indian": "indian",
    "indianpines": "indian",
    "indian_pines": "indian",
    "ip": "indian",
    "longkou": "longkou",
    "whu-hi-longkou": "longkou",
    "whu_hi_longkou": "longkou",
    "lk": "longkou",
    "hanchuan": "hanchuan",
    "berlin": "berlin",
    "houston13": "houston13",
    "houston_13": "houston13",
    "houston": "houston13",
    "casi": "houston13",
    "dftc2013": "houston13",
    "botswana": "botswana",
    "honghu": "honghu",
    "loukia": "loukia",
    "dioni": "dioni",
    "salinas": "salinas",
    "salinas_valley": "salinas",
    "sv": "salinas",
    "ksc": "ksc",
    "washingtondcmall": "washingtondcmall",
}


def _canonical_dataset(dataset: str) -> str:
    key = str(dataset).strip().lower()
    try:
        return DATASET_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(spec[3] for spec in DATASET_SPECS.values())
        raise ValueError(f"Unsupported release dataset {dataset!r}. Supported: {supported}") from exc


def get_data_root() -> Path:
    """Return the configured dataset root.

    HSI_DATA_ROOT may point anywhere.  Without it, the release keeps the
    historical ``./datasets`` layout relative to the current working directory.
    """

    return Path(os.environ.get("HSI_DATA_ROOT", "datasets")).expanduser().resolve()


def canonical_dataset_name(dataset: str) -> str:
    """Use the same scene identity for file loading and model adapters."""
    return DATASET_SPECS[_canonical_dataset(dataset)][3]


def _dataset_spec(dataset: str) -> tuple[Path, Path, Path, str]:
    key = _canonical_dataset(dataset)
    directory, image_name, label_name, short_name = DATASET_SPECS[key]
    ds_dir = get_data_root() / directory
    return ds_dir, ds_dir / image_name, ds_dir / label_name, short_name


def make_offline_pchip_tag(center_min_nm: float, center_max_nm: float, out_chans: int) -> str:
    return f"{int(round(center_min_nm))}_{int(round(center_max_nm))}_{int(out_chans)}"


def get_offline_pchip_path(dataset: str, offline_pchip_tag: str) -> str:
    ds_dir, _, _, short_name = _dataset_spec(dataset)
    return str(ds_dir / f"{short_name}_pchip_{offline_pchip_tag}.mat")


def validate_dataset_files(
    datasets: list[str] | tuple[str, ...],
    *,
    require_offline_pchip: bool = False,
    offline_pchip_tag: str = "350_2500_128",
) -> list[dict[str, str]]:
    """Fail fast and return a machine-readable manifest of required files."""

    manifest: list[dict[str, str]] = []
    missing: list[str] = []
    for dataset in datasets:
        ds_dir, image_path, label_path, short_name = _dataset_spec(dataset)
        paths = [image_path, label_path]
        pchip_path = Path(get_offline_pchip_path(dataset, offline_pchip_tag))
        if require_offline_pchip:
            paths.append(pchip_path)
        for path in paths:
            if not path.is_file():
                missing.append(str(path))
        manifest.append(
            {
                "dataset": short_name,
                "directory": str(ds_dir),
                "image": str(image_path),
                "label": str(label_path),
                "offline_pchip": str(pchip_path),
            }
        )
    if missing:
        details = "\n  - ".join(missing)
        raise FileNotFoundError(f"Missing required dataset files:\n  - {details}")
    return manifest


def _pick_mat_array(mat_dict: dict, *, prefer_3d: bool) -> tuple[str | None, np.ndarray | None]:
    arrays = [
        (key, value)
        for key, value in mat_dict.items()
        if not key.startswith("__") and isinstance(value, np.ndarray)
    ]
    preferred_ndim = 3 if prefer_3d else 2
    preferred = [(key, value) for key, value in arrays if value.ndim == preferred_ndim]
    candidates = preferred or arrays
    if not candidates:
        return None, None
    return max(candidates, key=lambda item: item[1].size)


def _load_mat_image(path: str | Path) -> np.ndarray:
    _, array = _pick_mat_array(sio.loadmat(path), prefer_3d=True)
    if array is None or array.ndim != 3:
        raise RuntimeError(f"No 3D HSI cube found in {path}")
    return np.asarray(array, dtype=np.float32)


def _load_mat_label(path: str | Path) -> np.ndarray:
    _, array = _pick_mat_array(sio.loadmat(path), prefer_3d=False)
    if array is None or array.ndim != 2:
        raise RuntimeError(f"No 2D ground-truth array found in {path}")
    return np.asarray(array, dtype=np.int32)


def normalize_hsi_cube(
    image: np.ndarray,
    mode: str = "band_percentile_minmax",
    p_low: float = 1.0,
    p_high: float = 99.0,
    eps: float = 1e-8,
) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    if mode in (None, "none", "raw"):
        return image.astype(np.float32, copy=False)
    if image.ndim != 3:
        raise ValueError(f"normalize_hsi_cube expects HWC input, got shape={image.shape}")
    if not 0.0 <= float(p_low) < float(p_high) <= 100.0:
        raise ValueError(f"Expected 0 <= p_low < p_high <= 100, got {p_low}, {p_high}")
    if mode == "global_minmax":
        lower = float(image.min())
        upper = float(image.max())
        return ((image - lower) / (upper - lower + eps)).astype(np.float32)
    if mode == "band_percentile_minmax":
        flat = image.reshape(-1, image.shape[-1])
        lower = np.percentile(flat, p_low, axis=0).astype(np.float32)
        upper = np.percentile(flat, p_high, axis=0).astype(np.float32)
        upper = np.maximum(upper, lower + eps)
        clipped = np.clip(image, lower[None, None, :], upper[None, None, :])
        return ((clipped - lower) / (upper - lower + eps)).astype(np.float32)
    raise ValueError(f"Unknown normalize mode: {mode}")


def load_offline_pchip_valid_mask(
    dataset: str,
    offline_pchip_tag: str,
    expected_len: int | None = None,
) -> np.ndarray:
    path = get_offline_pchip_path(dataset, offline_pchip_tag)
    if not Path(path).is_file():
        raise FileNotFoundError(f"Offline PCHIP file not found: {path}")
    data = sio.loadmat(path)
    if "valid_mask" not in data:
        raise RuntimeError(f"Offline PCHIP file is missing valid_mask: {path}")
    mask = np.asarray(data["valid_mask"]).squeeze()
    if mask.ndim != 1:
        raise RuntimeError(f"valid_mask must be 1D after squeeze, got {mask.shape}: {path}")
    if expected_len is not None and mask.shape[0] != int(expected_len):
        raise RuntimeError(
            f"valid_mask length mismatch for {dataset}: got {mask.shape[0]}, "
            f"expected {expected_len} ({path})"
        )
    return mask.astype(np.float32) > 0.5


def load_full_scene(
    dataset: str,
    return_gt: bool = False,
    *,
    use_offline_pchip: bool = False,
    offline_pchip_tag: str | None = None,
    normalize: bool = True,
    normalize_mode: str = "band_percentile_minmax",
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    ds_dir, raw_image_path, label_path, _ = _dataset_spec(dataset)
    if not ds_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")
    if use_offline_pchip:
        if not offline_pchip_tag:
            raise ValueError("use_offline_pchip=True requires offline_pchip_tag")
        image_path = Path(get_offline_pchip_path(dataset, offline_pchip_tag))
    else:
        image_path = raw_image_path
    if not image_path.is_file():
        raise FileNotFoundError(f"HSI cube not found: {image_path}")
    scene = _load_mat_image(image_path)
    if normalize:
        scene = normalize_hsi_cube(scene, mode=normalize_mode, p_low=p_low, p_high=p_high)
    if not return_gt:
        return scene, None
    if not label_path.is_file():
        raise FileNotFoundError(f"Ground-truth file not found: {label_path}")
    return scene, _load_mat_label(label_path)


def load_data(
    dataset: str,
    *,
    use_offline_pchip: bool = False,
    offline_pchip_tag: str | None = None,
    normalize: bool = False,
    normalize_mode: str = "band_percentile_minmax",
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> tuple[np.ndarray, np.ndarray]:
    image, label = load_full_scene(
        dataset,
        return_gt=True,
        use_offline_pchip=use_offline_pchip,
        offline_pchip_tag=offline_pchip_tag,
        normalize=normalize,
        normalize_mode=normalize_mode,
        p_low=p_low,
        p_high=p_high,
    )
    if label is None:
        raise RuntimeError(f"Ground truth is required for downstream evaluation: {dataset}")
    return image.astype(np.float32), label.astype(np.int64)


def readdata(
    type: str,
    dataset: str,
    windowsize: int,
    train_num: int,
    val_num: int,
    num: int,
    use_offline_pchip: bool = False,
    offline_pchip_tag: str | None = None,
    norm_mode: str = "band_percentile_minmax",
    p_low: float = 1.0,
    p_high: float = 99.0,
    sampling: str | None = None,
):
    """Build the archived benchmark split or the original single-split example."""

    if str(type).lower() != "none":
        raise ValueError("The release supports only --type none")
    original_image, original_label = load_data(
        dataset,
        use_offline_pchip=use_offline_pchip,
        offline_pchip_tag=offline_pchip_tag,
        normalize=False,
    )
    halfsize = (int(windowsize) - 1) // 2
    image = np.pad(original_image, ((halfsize, halfsize), (halfsize, halfsize), (0, 0)), "edge")
    if sampling is not None:
        if (norm_mode, p_low, p_high) != ("band_percentile_minmax", 1., 99.):
            raise ValueError("Benchmark preprocessing requires the original 1st/99th percentiles")
        from .benchmark_splits import benchmark_data
        return benchmark_data(canonical_dataset_name(dataset), original_label, image, sampling,
                              num, train_num, windowsize, val_num)
    label = np.pad(original_label, ((halfsize, halfsize), (halfsize, halfsize)), "constant")
    image = normalize_hsi_cube(image, mode=norm_mode, p_low=p_low, p_high=p_high)

    number_class = int(np.max(original_label))
    per_class_count = np.array([np.count_nonzero(label == i + 1) for i in range(number_class)], dtype=np.int64)
    total_num = int(per_class_count.sum())
    train_per_class = np.full(number_class, int(train_num), dtype=np.int64)
    # Preserve the paper-run split rule from the original implementation. In
    # particular, the 20-sample Oats class in Indian Pines contributes 15
    # training pixels when train_num=20.
    train_per_class[per_class_count <= train_per_class] = 15
    valid_per_class = ((per_class_count / max(1, total_num)) * int(val_num)).astype(np.int32)
    if np.any(train_per_class + valid_per_class > per_class_count):
        raise ValueError(f"Requested train/validation split exceeds available samples for {dataset}")

    bands = image.shape[-1]
    train_image = np.zeros((int(train_per_class.sum()), windowsize, windowsize, bands), dtype=np.float32)
    train_label = np.zeros(int(train_per_class.sum()), dtype=np.int64)
    validation_image = np.zeros((int(valid_per_class.sum()), windowsize, windowsize, bands), dtype=np.float32)
    validation_label = np.zeros(int(valid_per_class.sum()), dtype=np.int64)
    train_index = np.zeros((int(train_per_class.sum()), 2), dtype=np.int32)
    val_index = np.zeros((int(valid_per_class.sum()), 2), dtype=np.int32)

    all_indices: list[np.ndarray] = []
    train_offset = 0
    val_offset = 0
    for class_index in range(number_class):
        rows, cols = np.where(label == class_index + 1)
        indices = np.stack([rows, cols], axis=1).astype(np.int64)
        # Preserve the published split semantics: reset the same seed for each
        # class before shuffling that class's coordinates.
        rng = np.random.RandomState(int(num))
        rng.shuffle(indices)
        all_indices.append(indices)
        n_train = int(train_per_class[class_index])
        n_valid = int(valid_per_class[class_index])
        for local_index, (row, col) in enumerate(indices[:n_train]):
            out_index = train_offset + local_index
            train_image[out_index] = image[
                row - halfsize : row + halfsize + 1,
                col - halfsize : col + halfsize + 1,
            ]
            train_label[out_index] = class_index
            train_index[out_index] = (row, col)
        for local_index, (row, col) in enumerate(indices[n_train : n_train + n_valid]):
            out_index = val_offset + local_index
            validation_image[out_index] = image[
                row - halfsize : row + halfsize + 1,
                col - halfsize : col + halfsize + 1,
            ]
            validation_label[out_index] = class_index
            val_index[out_index] = (row, col)
        train_offset += n_train
        val_offset += n_valid

    return (
        train_image,
        train_label,
        validation_image,
        validation_label,
        train_per_class,
        valid_per_class,
        train_index,
        val_index,
        all_indices,
        image,
        label,
        total_num,
    )
