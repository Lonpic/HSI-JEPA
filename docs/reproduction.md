# Reproduction protocol

Start from [PLR](../configs/plr.json) or [SSM](../configs/ssm.json) to train a model.
For another seed, change both `condition.seed` and `hyperparameters.seed` in a copy
of the recipe. The [MAE](../configs/mae.json) recipe implements the internal reconstruction control.

## Pretraining

- Sources, in order: LongKou, HanChuan, Botswana, HongHu, Loukia, Dioni, Berlin, Houston13.
- PCHIP: 350–2500 nm, 128 anchors, valid-support masks, band-wise first/99th-percentile clipping and min–max scaling.
- Input: 27×27×128 · 3×3 spatial patches · random token mask ratio 0.8.
- Each source contributes 32 windows per update from a fixed 10,000-window pool.
- 35 epochs, 312 updates per epoch, 10,920 updates in total.
- AdamW: peak learning rate 0.001, weight decay 0.0001 · two warmup epochs, followed by cosine warm restarts with T0=5 and Tmult=2.
- EMA: 0.996. Full precision. Original source order and gradient mean convention are retained.

The extracted loops keep the source forward/backward order, original masking and
augmentation calls, optimizer/EMA ordering, and iterator persistence. Paths,
configuration loading, output checks, and package imports are adapted for an
independent checkout.

Use a fresh output directory for a new condition. An interrupted pretraining run
can resume from its `latest.pt` only when the recorded recipe and source hashes
match. A short smoke run has a different update target and must not be resumed
as the formal experiment. Completed directories are rejected by single-run CLIs.

## Downstream

[Benchmark coordinates](data.md#benchmark-coordinates) cover nine random-pixel scenes and
eight spatially disjoint scenes. Use `--sampling random` or `--sampling disjoint`.
Use `--labels-per-class 5`, `10`, `15` or `20` for random sampling.
Spatial evaluation uses the 20-label budget and training-window percentile estimates.

The shared encoder is frozen,
the MLP is trained throughout, and the predictor is frozen for 30 epochs and
trained for the following 270. Seen source adapters and their batch-normalization
state remain frozen. An unseen adapter is initialized from the source-adapter
parameter mean and is trained. The main recipe uses staged adaptation for every
scene, including LongKou.

The final epoch supplies the test predictions. The [paper results](benchmarks.md)
give each scene equal weight and report the mean and sample standard deviation across
five runs. Preview the nine SSM commands with 20 training labels per class.

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling random --labels-per-class 20 --data-root /path/to/datasets --output runs/ssm --batch-size 512 --dry-run
```

Remove `--dry-run` to start the jobs. The runner writes a separate directory for each
protocol, budget, split, seed and scene. Use a separate output root for each checkpoint.

## Eight-scene example

Omitting the sampling flags preserves the earlier example. It uses a single pretrained
model and one partition, with 20 training pixels per class except 15 for Indian Pines Oats.
It repeats adaptation five times on each of the eight scenes in
[downstream.json](../configs/downstream.json). The nine-scene benchmark also includes Washington DC Mall.

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --data-root /path/to/datasets --output runs/ssm_fixed --batch-size 512 --gpu 0 --dry-run
```

GPU caching and CPU data loaders have different random-number consumption.
Use the recorded GPU-cache options for a paper-protocol rerun. CPU tests validate
the numerical implementation, not equality of complete training trajectories
across software versions or hardware. Match the recorded environment for the
closest reproduction.

## Workflow check and resume

After following the README's environment, weight-download and Indian Pines preparation steps,
check both adaptation stages in a separate directory with the full batch size limit of 512.

```bash
python finetune.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --dataset Indian --data-root /path/to/datasets --output runs/ssm_indian_check --batch-size 512 --smoke-epochs 32 --gpu 0
python evaluate.py --checkpoint runs/ssm_indian_check/latest.pt --data-root /path/to/datasets --output runs/ssm_indian_check_eval --batch-size 512 --gpu 0
```

This trains 32 epochs, crossing the predictor-unfreezing boundary after epoch 30. It writes
`smoke_complete.json` for this abbreviated run. Evaluation still processes every
held-out labeled pixel, but these short-run scores are not the README results.

To continue that same run to epoch 300, omit `--smoke-epochs` and keep every other training option.

```bash
python finetune.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --dataset Indian --data-root /path/to/datasets --output runs/ssm_indian_check --batch-size 512 --gpu 0
```

Fine-tuning automatically restores the model, optimizer, scheduler and random state from
`latest.pt`. Checkpoints are saved every ten epochs, at a requested smoke endpoint, and at
epoch 300. A changed recipe, input data or pretrained file is rejected on resume. A completed
run is also rejected. Choose a fresh output directory for another run.

The standard training and evaluation batch size limit is 512. With fewer samples, training
uses the entire training set in one batch. Changing the training batch size can change the
optimization trajectory. For large images, use
`evaluate.py --cpu-scene` to keep the cube in system memory while the model runs on the GPU.
Evaluation otherwise respects the checkpoint's `gpu_full_test_cache` setting.

## Outputs

Pretraining writes `latest.pt`, `config.json`, `steps.jsonl`, and `complete.json`.
Downstream writes `latest.pt`, `initial.json`, `history.json`, `split.npz`,
`test_predictions.npz`, `metrics.json`, and `complete.json`. Downstream checkpoints
created by this package include the metadata needed by `evaluate.py`.

The README summarizes the recorded main results. New training and evaluation runs
write their predictions and metrics to the selected output directory.
