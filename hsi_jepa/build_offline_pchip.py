# -*- coding: utf-8 -*-
import os
import argparse
import numpy as np
import scipy.io as sio
from scipy.interpolate import PchipInterpolator

from .data_read import (
    load_full_scene,
    get_offline_pchip_path,
    make_offline_pchip_tag,
)
from .hsi_wavelengths import (
    get_wvs,
    get_shared_wvs,
    resolve_dataset_key,
)


def merge_duplicate_wavelengths_np(wvs_nm: np.ndarray):
    """
    返回:
        sort_idx: 原始波长排序索引
        w_sorted: 排序后的波长
        w_unique: 去重后的波长
        U:       (C_in, C_unique) 的平均矩阵
                 x_sorted @ U -> x_unique
    """
    wvs_nm = np.asarray(wvs_nm, dtype=np.float64)
    sort_idx = np.argsort(wvs_nm)
    w_sorted = wvs_nm[sort_idx]

    w_unique, inv, counts = np.unique(w_sorted, return_inverse=True, return_counts=True)

    C_in = w_sorted.shape[0]
    C_u = w_unique.shape[0]
    U = np.zeros((C_in, C_u), dtype=np.float32)
    U[np.arange(C_in), inv] = 1.0 / counts[inv]

    return sort_idx, w_sorted, w_unique, U


def pchip_resample_scene(
    scene_hwc: np.ndarray,
    wvs_nm: np.ndarray,
    target_wvs_nm: np.ndarray,
    row_chunk: int = 64,
    zero_invalid: bool = True,
):
    """
    对整幅 HWC 高光谱图像，沿光谱维做离线 PCHIP。
    为节省内存，按 row_chunk 分块处理。
    """
    scene_hwc = np.asarray(scene_hwc, dtype=np.float32)
    H, W, C = scene_hwc.shape

    sort_idx, w_sorted, w_unique, U = merge_duplicate_wavelengths_np(wvs_nm)

    if w_unique.shape[0] < 2:
        raise ValueError("Unique wavelength count < 2, cannot run PCHIP.")

    support_min = float(w_unique.min())
    support_max = float(w_unique.max())

    target_wvs_nm = np.asarray(target_wvs_nm, dtype=np.float64)
    valid_mask = (target_wvs_nm >= support_min) & (target_wvs_nm <= support_max)

    out = np.zeros((H, W, target_wvs_nm.shape[0]), dtype=np.float32)

    for y0 in range(0, H, row_chunk):
        y1 = min(y0 + row_chunk, H)

        # (chunk_h, W, C) -> (N_spec, C)
        chunk = scene_hwc[y0:y1, :, :]
        chunk = chunk[:, :, sort_idx]
        chunk = chunk.reshape(-1, C).astype(np.float32, copy=False)

        # duplicate wavelength merge
        chunk_u = chunk @ U   # (N_spec, C_unique)

        # vectorized PCHIP along axis=1
        interp = PchipInterpolator(w_unique, chunk_u, axis=1, extrapolate=False)
        chunk_out = interp(target_wvs_nm).astype(np.float32)   # (N_spec, C_out)
        chunk_out[~np.isfinite(chunk_out)] = 0.0

        if zero_invalid:
            chunk_out[:, ~valid_mask] = 0.0

        out[y0:y1, :, :] = chunk_out.reshape(y1 - y0, W, -1)

    return out, valid_mask.astype(np.uint8), support_min, support_max, int(w_unique.shape[0])


def process_one_dataset(
    dataset: str,
    center_min_nm: float,
    center_max_nm: float,
    out_chans: int,
    row_chunk: int,
):
    if row_chunk <= 0:
        raise ValueError("row_chunk must be positive")
    if dataset.lower() == "washingtondcmall":
        from .data_read import get_data_root
        from .washington import save_inputs
        key = "HYDICE"
        wvs_src_nm = save_inputs(get_data_root() / "Washington DC")
    else:
        key = resolve_dataset_key(dataset)
        wvs_src_nm = get_wvs(
            key, normalize="none", allow_nonmonotonic=True, allow_duplicates=True,
        ).cpu().numpy()
    # 读取“原始整图”，这里显式 normalize=False
    scene, gt = load_full_scene(
        dataset,
        return_gt=True,
        use_offline_pchip=False,
        normalize=False,
    )

    wvs_tgt_nm = get_shared_wvs(
        center_min_nm,
        center_max_nm,
        out_chans,
        normalize="none",
    ).cpu().numpy()

    if int(wvs_src_nm.shape[0]) != int(scene.shape[-1]):
        raise ValueError(
            f"[{dataset}] wavelength length mismatch: "
            f"len(wvs_src_nm)={wvs_src_nm.shape[0]} vs scene bands={scene.shape[-1]}"
        )

    out_cube, valid_mask, support_min, support_max, unique_bands = pchip_resample_scene(
        scene_hwc=scene,
        wvs_nm=wvs_src_nm,
        target_wvs_nm=wvs_tgt_nm,
        row_chunk=row_chunk,
        zero_invalid=True,
    )
    valid_idx = np.where(valid_mask > 0)[0].astype(np.int32)
    if valid_idx.size == 0:
        raise ValueError(f"[{dataset}] valid_idx is empty after offline PCHIP.")

    left_valid_idx = np.array([int(valid_idx[0])], dtype=np.int32)
    right_valid_idx = np.array([int(valid_idx[-1])], dtype=np.int32)

    tag = make_offline_pchip_tag(center_min_nm, center_max_nm, out_chans)
    save_path = get_offline_pchip_path(dataset, tag)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    save_dict = {
        "cube": out_cube.astype(np.float32),
        "wvs_source_nm": wvs_src_nm.astype(np.float32),
        "wvs_target_nm": wvs_tgt_nm.astype(np.float32),
        "valid_mask": valid_mask.astype(np.uint8),
        "valid_idx": valid_idx,
        "left_valid_idx": left_valid_idx,
        "right_valid_idx": right_valid_idx,
        "support_min_nm": np.array([support_min], dtype=np.float32),
        "support_max_nm": np.array([support_max], dtype=np.float32),
        "source_dataset": np.array([str(dataset)], dtype=object),
        "source_wave_key": np.array([str(key)], dtype=object),
        "offline_pchip_tag": np.array([tag], dtype=object),
        "unique_source_bands": np.array([unique_bands], dtype=np.int32),
    }

    # GT 一起存进去，方便以后检查；训练时仍可以继续读原 GT
    if gt is not None:
        save_dict["gt"] = gt.astype(np.int32)

    sio.savemat(save_path, save_dict)

    print(
        f"[done] ds={dataset} "
        f"raw_shape={tuple(scene.shape)} -> pchip_shape={tuple(out_cube.shape)} "
        f"support_nm=({support_min:.2f},{support_max:.2f}) "
        f"save={save_path}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, required=True,
                        help="Comma-separated datasets, e.g. Indian,LongKou,Berlin")
    parser.add_argument("--center_min_nm", type=float, required=True)
    parser.add_argument("--center_max_nm", type=float, required=True)
    parser.add_argument("--out_chans", type=int, required=True)
    parser.add_argument("--row_chunk", type=int, default=64,
                        help="How many rows to process per chunk")
    args = parser.parse_args()

    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]
    if len(ds_list) == 0:
        raise ValueError("No datasets provided.")

    print(
        f"[build_offline_pchip] datasets={ds_list} "
        f"target_nm=[{args.center_min_nm},{args.center_max_nm}] "
        f"out_chans={args.out_chans} row_chunk={args.row_chunk}"
    )

    for ds in ds_list:
        process_one_dataset(
            dataset=ds,
            center_min_nm=args.center_min_nm,
            center_max_nm=args.center_max_nm,
            out_chans=args.out_chans,
            row_chunk=args.row_chunk,
        )


if __name__ == "__main__":
    main()
