# Pretrained checkpoints

[Quick start](../README.md#quick-start) · [中文使用说明](../README_zh.md#快速上手) · [Model guide](../docs/model_zoo.md) · [SHA-256 manifest](manifest.json)

## Release pair

Download the PLR or SSM checkpoint from [GitHub Releases](https://github.com/Lonpic/HSI-JEPA/releases).
Place each `.pt` file in `checkpoints/` alongside [manifest.json](manifest.json).

| File | Objective | Recipe |
|---|---|---|
| `HSI-SSM-JEPA.pt` | Spatial structure matching | [SSM](../configs/ssm.json) |
| `HSI-PLR-JEPA.pt` | Pointwise latent regression | [PLR](../configs/plr.json) |

Both pretrained checkpoints are released under the [MIT License](../LICENSE).

Run the following check on CPU from the repository root. Use `--model ssm` or `--model plr` for one file.

```bash
python scripts/verify_checkpoints.py --record runs/checkpoint_verification.json
```

The verifier checks the byte count and SHA-256 before loading each file, then checks the
recipe, epoch and update counts, strict parameter loading and finite encoder outputs.
Both checkpoints include optimizer and random state. Only load trusted full-state files
because PyTorch uses `weights_only=False` for these archives.

Run `finetune.py` to learn a target-scene classifier. Point `evaluate.py` at the resulting
`latest.pt`. [Evaluation protocols](../docs/benchmarks.md)

## 中文说明

PLR 和 SSM 两份预训练权重均采用 [MIT 许可证](../LICENSE)。

从 [GitHub Releases](https://github.com/Lonpic/HSI-JEPA/releases) 下载所需的权重，放在 `checkpoints/` 下，与 [manifest.json](manifest.json) 同级。
在仓库根目录运行上方命令即可在 CPU 上校验两份权重。只下载一份时，加上 `--model ssm` 或 `--model plr`。

每份预训练权重都含完整训练状态，请只加载可信来源的文件。两份模型均需用目标场景的标注训练分类头，
再将生成的 `latest.pt` 交给独立评估脚本。[实验设置和运行命令](../docs/benchmarks_zh.md)
