# Evaluation protocols

[中文](benchmarks_zh.md) · [Main results](../README.md#results) · [Data](data.md)

The tables show the paper’s results with 20 training labels per class. Each run gives equal weight to each scene.
We report the mean ± sample standard deviation across five runs.

## Random pixel sampling

We sample training pixels by class across nine scenes. The validation and test sets stay fixed
as the number of training labels per class increases from 5 to 10, 15 and 20.
The Oats class in Indian Pines has at most 15 training labels.

| Model | OA (%) | AA (%) | κ × 100 |
|---|---:|---:|---:|
| HSI-PLR-JEPA | 95.17 ± 0.30 | 95.96 ± 0.12 | 94.34 ± 0.37 |
| **HSI-SSM-JEPA** | **96.37 ± 0.54** | **96.94 ± 0.36** | **95.70 ± 0.63** |

[Nine-scene results](../README.md#per-scene-results) · [Compare label budgets](../README.md#random-pixel-sampling)

## Spatially disjoint windows

We exclude sample centers in the yellow buffer on both sides of the line so that no training or validation window shares pixels with a 27×27 test window.
The first two runs on HanChuan and LongKou illustrate how the test centers stay fixed as we resample the training and validation centers.

![Line, buffer and sample centers on HanChuan and LongKou](../assets/paper/spatial_partition.png)

Only three of the 16 classes in Indian Pines remain in its test set, so we report the other eight scenes.
AA averages the classes present in each test set.

| Model | OA (%) | AA (%) | κ × 100 |
|---|---:|---:|---:|
| HSI-PLR-JEPA | 67.60 ± 2.43 | 66.47 ± 3.64 | 60.68 ± 3.06 |
| **HSI-SSM-JEPA** | **72.34 ± 0.63** | **74.27 ± 0.93** | **66.36 ± 0.78** |

[Per-scene OA, AA and κ](../README.md#spatially-disjoint-sampling)

## Run a benchmark

Prepare the [data](data.md) and [pretrained weights](../checkpoints/README.md), then choose one command for a single run.
Append `--dry-run` to preview the fine-tuning commands for each scene.

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling random --labels-per-class 20 --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling disjoint --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
```

Add `--datasets KSC` to test only KSC. For PLR, change the checkpoint filename to `HSI-PLR-JEPA.pt`
and the output directory to `runs/plr`. [Single-scene and nine-scene examples](../README.md#4-fine-tuning-and-evaluation) · [Training protocol](reproduction.md#downstream)
