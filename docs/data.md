# Datasets and preprocessing

Provide the original datasets in the following structure. `--data-root` selects
the parent directory. Use the identifiers in the commands below.

| Scene | Directory | Image file | Ground-truth file | Pretraining | Downstream |
|---|---|---|---|---|---|
| Indian Pines | Indian | Indian_pines_corrected.mat | Indian_pines_gt.mat | No | Yes |
| LongKou | WHU-Hi-LongKou | WHU_Hi_LongKou.mat | WHU_Hi_LongKou_gt.mat | Yes | Yes |
| HanChuan | WHU-Hi-HanChuan | WHU_Hi_HanChuan.mat | WHU_Hi_HanChuan_gt.mat | Yes | Yes |
| HongHu | WHU-Hi-HongHu | WHU_Hi_HongHu.mat | WHU_Hi_HongHu_gt.mat | Yes | Yes |
| Houston13 | Houston | CASI.mat | CASI_gnd_flag.mat | Yes | Yes |
| Botswana | Botswana | Botswana.mat | Botswana_gt.mat | Yes | Yes |
| Salinas | Salinas | Salinas_corrected.mat | Salinas_gt.mat | No | Yes |
| KSC | KSC | KSC.mat | KSC_gt.mat | No | Yes |
| Washington DC Mall | Washington DC | dc.tif | dctest.project | No | Yes |
| Berlin | Berlin | data_HS_LR.mat | Berlin_groundtruth.mat | Yes | No |
| Loukia | Loukia | Loukia.mat | Loukia_GT.mat | Yes | No |
| Dioni | Dioni | Dioni.mat | Dioni_GT.mat | Yes | No |

Original image cubes are not redistributed. Use each dataset provider's download
process and terms. The recorded spatial-resolution source references are preserved
in `configs/gsd_metadata.json`; source-grid identification matters for the SSM kernel.

## Indian Pines

Download [Indian_pines_corrected.mat](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat)
and [Indian_pines_gt.mat](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat)
from the [Hugging Face mirror](https://huggingface.co/datasets/danaroth/indian_pines/tree/main).
Use the corrected 200-band image. Place both files in `datasets/Indian/` and point
`--data-root` at `datasets/`. [Single-scene example](../README.md#single-scene-data)

## Shared wavelength grid

To prepare all 12 distinct scenes used in pretraining and evaluation, include the
[Purdue files](#washington-dc-mall) and run these commands from the repository root.

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets all
```

For only the nine evaluation scenes, use the following command instead. This group
also includes Washington DC Mall and requires `tifffile`.

```bash
python prepare_data.py --data-root /path/to/datasets --datasets evaluation
```

To select individual scenes, use a comma-separated list such as `--datasets Indian,Salinas`
or specify one scene with `--datasets Indian`. The script processes one scene at a time.
Omitting `--datasets` preserves the original eleven-scene workflow and skips Washington
DC Mall. Target adaptation needs only the requested scenes. Keep the original inputs next
to the cache for the runtime checks.

The builder reads the retained sensor wavelength tables and creates files ending
in `pchip_350_2500_128.mat` beside the original data. The spectral grid is
350–2500 nm with 128 uniformly spaced anchors. Each cache includes a valid-support
mask and the target wavelengths. PCHIP changes spectral coordinates, not spatial
coordinates. The runtime clips each band at the first/99th percentiles and scales
it to [0,1]. Pretraining and target-scene normalization follow their original
recorded paths, including edge padding in the downstream path.

The Berlin input is the 1723×476×244 resampled benchmark grid. Its nominal sampling
is 13.89 m in this experiment, rather than the sensor's native 30 m. The raw MAT
does not contain a geotransform; the archived metadata explicitly describe the
version-identification basis. Do not substitute another Berlin image while
retaining this spatial weighting.

## Washington DC Mall

Obtain `dc.tif` and `dctest.project` from the [Purdue HYDICE archive](https://engineering.purdue.edu/~biehl/Hyperspectral_Project.zip)
on the [MultiSpec data page](https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html).
Save the [wavelength table](https://www.lars.purdue.edu/home/image_data/hydice_dc_wavelengths.html)
as the original HTML. Place all three files under the data root.

```text
Washington DC/
├── dc.tif
├── dctest.project
└── hydice_dc_wavelengths.html
```

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets WashingtonDCMall
```

The [reader](../hsi_jepa/washington.py) checks the 1280×307 image, the 191 retained bands
and 60 nonoverlapping MultiSpec fields. The fields define the seven-class label map
with 8,079 labeled pixels. The experiment resamples these labels into training, validation
and test sets. Keep the generated `raw.mat` and `labels.mat` inputs beside the PCHIP cache.

## Benchmark coordinates

[Metadata](../data/benchmark_splits.json) records the shape and SHA-256 of each label
map and the [coordinate archive](../data/benchmark_splits.npz). Coordinates use zero-based
row and column indices in the original scene. No image cube is required to inspect them.

- **Random pixels.** For each split, draw 20 labels per class (15 for Indian Pines Oats).
  Validation takes `floor(100 × class_count / total_labeled_count)` per class.
  Remaining labels form the test set. The [loader](../hsi_jepa/benchmark_splits.py)
  rebuilds this split and uses the archived ordering to take nested 5-, 10- or 15-label
  subsets. Validation and test pixels stay fixed at every budget.
- **Disjoint windows.** Each scene has a fixed test set and five pairs of training and
  validation sets. The loader checks that neither training nor validation windows
  intersect any test window. Only pixels covered by training windows contribute to the
  percentile estimates. [Scene coverage](benchmarks.md#spatially-disjoint-windows)
  varies by class.
- **Original eight-scene example.** Without sampling flags, the runner uses the
  [fixed coordinates](../data/splits/). [Sample counts and checksums](../data/split_cardinalities.json)

Five downstream scenes supplied unlabeled full scenes during pretraining. Spatial separation
applies to the supervised protocol. [Benchmark commands](benchmarks.md#run-a-benchmark)
