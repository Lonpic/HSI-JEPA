"""Read the Washington DC Mall HYDICE scene and the 60 Purdue MultiSpec fields."""
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat, savemat


def read_fields(project):
    lines = project.read_text(encoding="ascii").splitlines()
    gt = np.zeros((1280, 307), dtype=np.uint8)
    fields = 0
    for i, line in enumerate(lines):
        if not line.startswith("F1\t"):
            continue
        header = line.split("\t")
        cls = int(header[4])
        r1, c1 = map(int, lines[i + 1].split("\t")[1:])
        r2, c2 = map(int, lines[i + 2].split("\t")[1:])
        if not (1 <= cls <= 7 and 1 <= r1 <= r2 <= 1280 and 1 <= c1 <= c2 <= 307):
            raise ValueError("Invalid MultiSpec rectangle")
        region = gt[r1 - 1:r2, c1 - 1:c2]
        if region.any() or region.size != int(header[7]):
            raise ValueError("Unexpected or overlapping MultiSpec fields")
        region[:] = cls
        fields += 1
    if fields != 60 or np.bincount(gt.ravel())[1:].tolist() != [3834, 416, 175, 1928, 405, 1224, 97]:
        raise ValueError("Expected 60 project fields with 8,079 labeled pixels")
    return gt


def read_wavelengths(path):
    text = re.sub(r"<[^>]+>", "\n", path.read_text(encoding="latin1"))
    rows = re.findall(r"^\s*(\d+)\s+([\d.]+)\s+(\d+|x)\s*$", text, re.M)
    pairs = [(int(k), float(w)) for _, w, k in rows if k != "x"]
    if [n for n, _, _ in rows] != list(map(str, range(1, 211))) or [k for k, _ in pairs] != list(range(1, 192)):
        raise ValueError("Expected the Purdue HYDICE 210-to-191 band correspondence")
    waves = np.array([w for _, w in pairs], dtype=np.float32)
    if not np.all(np.diff(waves) > 0) or not np.allclose(waves[[0, -1]], [401.288, 2473.16]):
        raise ValueError("Unexpected HYDICE wavelengths")
    return waves


def save_inputs(directory: Path):
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError("For Washington DC Mall, run python -m pip install tifffile") from exc

    def locate(name):
        for folder in (directory, directory / "Purdue", directory / "Hyperspectral_Project"):
            if (folder / name).is_file():
                return folder / name
        raise FileNotFoundError(f"Missing {name} in {directory}. See docs/data.md.")

    labels = read_fields(locate("dctest.project"))
    waves = read_wavelengths(locate("hydice_dc_wavelengths.html"))
    raw = tifffile.imread(locate("dc.tif"))
    if raw.shape == (191, 1280, 307):
        raw = raw.transpose(1, 2, 0)
    if raw.shape != (1280, 307, 191) or raw.dtype != np.int16:
        raise ValueError("Expected the 191-band int16 Purdue HYDICE cube")
    # Preserve previously prepared input files and reject mismatching copies.
    for name, key, array in (("raw.mat", "cube", raw), ("labels.mat", "gt", labels)):
        path = directory / name
        if path.exists():
            if not np.array_equal(loadmat(path).get(key), array):
                raise ValueError(f"Existing input differs from the Purdue files at {path}")
        else:
            savemat(path, {key: array})
    return waves
