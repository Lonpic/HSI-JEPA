# Pretrained models

[Files and verification](../checkpoints/README.md#release-pair) · [Checksums](../checkpoints/manifest.json) · [Paper results](../README.md#results)

## Choose a model

| Model | Prediction objective | File | Recipe |
|---|---|---|---|
| **HSI-SSM-JEPA** | Match differences between pairs of target tokens, weighted by ground distance | `HSI-SSM-JEPA.pt` | [SSM](../configs/ssm.json) |
| **HSI-PLR-JEPA** | Predict the latent representation at each masked position | `HSI-PLR-JEPA.pt` | [PLR](../configs/plr.json) |

Both models use the same eight pretraining sources, 128 wavelength anchors between
350 and 2500 nm, 27×27 windows and 3×3 spatial patches. The six-layer encoder uses
128 dimensions and eight attention heads. The three-layer predictor uses 192 hidden
dimensions. [Method and code](method.md)

Each model has one checkpoint trained for 35 epochs (10,920 updates).
The [paper results](benchmarks.md) summarize five runs per model.

## Adapt to a target scene

Prepare the [target scene](data.md) and verify your chosen checkpoint. From the repository
root, run the following commands for SSM. For PLR, replace `ssm` with `plr` in the verifier,
use `HSI-PLR-JEPA.pt` and choose fresh output directories.

```bash
python scripts/verify_checkpoints.py --model ssm
python finetune.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --dataset Indian --data-root /path/to/datasets --output runs/ssm_indian --batch-size 512 --gpu 0
python evaluate.py --checkpoint runs/ssm_indian/latest.pt --data-root /path/to/datasets --output runs/ssm_indian_eval --batch-size 512 --gpu 0
```

The commands use the recorded batch size limit of 512 for both training and evaluation. Both models use the frozen shared encoder, predictor
and a new MLP for classification. See the [reproduction protocol](reproduction.md) for
the adaptation schedule and [evaluation guide](benchmarks.md#run-a-benchmark) for other splits.
