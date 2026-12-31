# Figure notes

## Paper figures

| Figure | Description | Vector | Preview |
|---|---|---|---|
| 1 | Pretraining, PLR, SSM and SBGR | [PDF](paper/pretraining.pdf) | [PNG](paper/pretraining.png) |
| 2 | Frozen encoder and supervised adaptation | [PDF](paper/adaptation.pdf) | [PNG](paper/adaptation.png) |
| 3 | Four scenes, six methods and the original A/B details | [PDF](paper/classification.pdf) | [PNG](paper/classification.png) |
| 4 | Nine methods at four label budgets | [PDF](paper/label_budgets.pdf) | [PNG](paper/label_budgets.png) |

These PDFs reproduce the figures supplied with the manuscript. In Fig. 3 the maps use
the first shared random pixel split with 20 training labels per class. Pixels outside the
test set appear in white. The plots below the maps summarize five runs.

## Per-scene results

Each marker shows the mean across five runs. Error bars show one sample standard deviation.

The [nine-scene charts](../README.md#per-scene-results) show OA with
5, 10, 15 and 20 training labels per class. The horizontal scale adapts to each budget.
The 20-label chart is also available in vector formats.
[English SVG](paper/scenes.svg) · [中文 SVG](paper/scenes_zh.svg) ·
[English PDF](paper/scenes.pdf) · [中文 PDF](paper/scenes_zh.pdf)

The [spatial partition figure](paper/spatial_partition.png) shows the first two draws on
HanChuan and LongKou. The spatially disjoint chart covers all eight eligible scenes.
[English SVG](paper/disjoint.svg) · [中文 SVG](paper/disjoint_zh.svg) ·
[English PDF](paper/disjoint.pdf) · [中文 PDF](paper/disjoint_zh.pdf)
