<h1 align="center">HSI-JEPA</h1>
<p align="center"><b>Spectral–Spatial Latent Prediction for Hyperspectral Image Classification</b></p>
<p align="center">Jiehui Chen · Yushi Chen · Qian Du</p>
<p align="center">
  <a href="https://doi.org/10.1109/JSTARS.2026.3769738">Paper</a> ·
  <a href="https://github.com/Lonpic/HSI-JEPA/releases">Pretrained Models</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#citation">Citation</a> ·
  <a href="README_zh.md">中文</a>
</p>

HSI-JEPA explores spectral–spatial prediction in latent space for hyperspectral image classification. Within a unified predictive framework, we examine how pointwise latent regression and spatial structure matching influence representation learning.

## Method

Both models predict a feature vector at each masked position from the visible patches of an image window.
A target encoder processes the complete, unperturbed window to provide the reference vectors. Its parameters track an exponential moving average of the context encoder’s parameters.

![HSI-JEPA pretraining with shared wavelengths, context and target branches, PLR or SSM, and SBGR](assets/paper/pretraining.png)

In **Fig. 1(b)**, the predictions for three masked positions form one triangle in latent space (filled dots). The corresponding targets form a second triangle (open circles).

- **HSI-PLR-JEPA** aligns corresponding vertices by minimizing the squared distance between each prediction and its target.
- **HSI-SSM-JEPA** aligns the directed edges. For every pair of distinct masked positions, it matches the predicted difference vector to the target difference vector in both direction and magnitude. Translating the entire predicted triangle leaves this loss unchanged.

SSM uses each source’s ground sampling distance (GSD) to convert the spacing between patch centers to meters. A multiscale kernel gives more weight to pairs that are closer on the ground.

[Pretraining figure (PDF)](assets/paper/pretraining.pdf) · [Equations and code](docs/method.md)

### Multi-source pretraining

We resample spectra onto 128 shared wavelength anchors and use a mask to mark each source’s valid spectral range.
Each update draws 32 windows from each of eight sources. Spherical-bisector gradient reconciliation (SBGR) adjusts conflicting gradient directions before updating the shared parameters.

### Downstream adaptation

We freeze the patch embedding and shared encoder throughout supervised adaptation. The MLP classifier trains for 300 epochs, and the predictor starts updating at epoch 31.
For scenes absent from pretraining, we also learn a new input projection.

<details>
<summary><b>Downstream adaptation diagram (Fig. 2)</b></summary>

![Input, frozen patch embedding and context encoder, predictor, Gaussian pooling and MLP classifier](assets/paper/adaptation.png)

[Adaptation figure (PDF)](assets/paper/adaptation.pdf) · [Training protocol](docs/reproduction.md)

</details>

## Results

### Random Pixel Sampling

For each run, we average overall accuracy (OA, %) across nine scenes, giving each scene equal weight. The table shows the mean ± sample standard deviation over five runs.

| Training labels per class | HSI-PLR-JEPA | HSI-SSM-JEPA |
|---:|---:|---:|
| 5 | 85.33 ± 0.81 | **87.87 ± 1.07** |
| 10 | 91.29 ± 0.67 | **93.60 ± 0.84** |
| 15 | 93.73 ± 0.56 | **95.40 ± 0.81** |
| 20 | 95.17 ± 0.30 | **96.37 ± 0.54** |

HSI-SSM-JEPA’s lead over HSI-PLR-JEPA in macro OA grows from **about 1.2 percentage points** with 20 training labels per class to **2.54 points** with five.

**Transfer to new sensors.** HSI-SSM-JEPA achieves **96.78%** macro OA across three AVIRIS scenes (Indian Pines, Salinas and KSC) and one HYDICE scene (Washington DC Mall).
Neither the four scenes nor the two sensors appeared in pretraining. We adapt the model to each scene with 20 training labels per class and a frozen encoder.

Validation labels are counted separately. At the highest budget, the Oats class in Indian Pines has 15 training labels.
[Compare nine methods in Fig. 4](assets/paper/label_budgets.pdf)

#### Per-scene results

<details open>
<summary><b>20 training labels per class</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_mobile.png">
  <img src="assets/paper/scenes.png" alt="Mean OA and sample standard deviation for PLR and SSM across nine scenes with random pixel sampling and 20 training labels per class.">
</picture>

[Vector figure](assets/paper/scenes.pdf)

<details>
<summary><b>View the nine-scene OA table for 20 labels per class</b></summary>

| Scene | HSI-PLR-JEPA | HSI-SSM-JEPA |
|---|---:|---:|
| LongKou | 97.24 ± 0.69 | **97.99 ± 1.02** |
| HanChuan | 93.09 ± 0.55 | **94.46 ± 1.52** |
| HongHu | 92.15 ± 0.65 | **92.71 ± 0.96** |
| Houston2013 | 90.87 ± 1.13 | **95.36 ± 1.68** |
| Botswana | 99.59 ± 0.21 | **99.67 ± 0.06** |
| Indian Pines | 89.35 ± 2.08 | **91.28 ± 1.98** |
| Salinas | 96.92 ± 0.79 | **97.83 ± 0.88** |
| KSC | 99.40 ± 0.29 | **99.66 ± 0.32** |
| Washington DC Mall | 97.96 ± 1.11 | **98.35 ± 1.35** |

The entries show OA (%) as the mean ± sample standard deviation over five runs.

</details>

</details>

<details>
<summary><b>5 training labels per class</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_5_mobile.png">
  <img src="assets/paper/scenes_5.png" alt="Mean OA and sample standard deviation for PLR and SSM across nine scenes with random pixel sampling and 5 training labels per class.">
</picture>

[Vector figure](assets/paper/scenes_5.pdf)

</details>

<details>
<summary><b>10 training labels per class</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_10_mobile.png">
  <img src="assets/paper/scenes_10.png" alt="Mean OA and sample standard deviation for PLR and SSM across nine scenes with random pixel sampling and 10 training labels per class.">
</picture>

[Vector figure](assets/paper/scenes_10.pdf)

</details>

<details>
<summary><b>15 training labels per class</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_15_mobile.png">
  <img src="assets/paper/scenes_15.png" alt="Mean OA and sample standard deviation for PLR and SSM across nine scenes with random pixel sampling and 15 training labels per class.">
</picture>

[Vector figure](assets/paper/scenes_15.pdf)

</details>

#### Classification maps and close-ups

![Indian Pines, Salinas, HanChuan and Houston2013 with A and B enlargements and six classification methods](assets/paper/classification.png)

**Fig. 3.** The maps and close-ups A and B show the first shared random pixel split with 20 training labels per class. White pixels fall outside the test set. The plots summarize all five runs.

[Full-resolution Fig. 3](assets/paper/classification.pdf) · [Figure notes](assets/README.md)

### Spatially Disjoint Sampling

Randomly sampled windows can overlap. We therefore evaluate both models on eight scenes where no training or validation window shares pixels with a test window.
With 20 training labels per class, macro OA over five runs is **67.60%** for HSI-PLR-JEPA and **72.34%** for HSI-SSM-JEPA.

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/disjoint_mobile.png">
  <img src="assets/paper/disjoint.png" alt="Mean overall accuracy and sample standard deviation for PLR and SSM across eight spatially disjoint scenes. Full values follow in the tables.">
</picture>

[Vector figure](assets/paper/disjoint.pdf) · [Split details](docs/benchmarks.md#spatially-disjoint-windows)

<details>
<summary><b>View OA, AA and κ for each scene</b></summary>

**HSI-PLR-JEPA**

| Scene | OA (%) | AA (%) | κ × 100 |
|---|---:|---:|---:|
| LongKou | 91.23 ± 1.07 | 86.50 ± 1.13 | 88.55 ± 1.37 |
| HanChuan | 62.96 ± 3.61 | 63.35 ± 5.80 | 54.26 ± 4.17 |
| HongHu | 56.17 ± 0.93 | 46.65 ± 1.51 | 49.24 ± 0.99 |
| Houston2013 | 58.80 ± 3.11 | 60.27 ± 3.14 | 55.35 ± 3.28 |
| Botswana | 76.14 ± 5.09 | 66.43 ± 6.02 | 72.79 ± 5.73 |
| Salinas | 48.12 ± 3.51 | 77.48 ± 8.29 | 33.06 ± 4.16 |
| KSC | 78.92 ± 7.99 | 60.98 ± 10.47 | 72.69 ± 10.14 |
| Washington DC Mall | 68.46 ± 11.19 | 70.10 ± 13.38 | 59.51 ± 13.54 |

**HSI-SSM-JEPA**

| Scene | OA (%) | AA (%) | κ × 100 |
|---|---:|---:|---:|
| LongKou | 96.80 ± 2.36 | 95.63 ± 4.24 | 95.80 ± 3.09 |
| HanChuan | 73.56 ± 3.43 | 73.33 ± 2.97 | 66.81 ± 3.89 |
| HongHu | 56.55 ± 1.10 | 48.68 ± 3.07 | 49.77 ± 1.24 |
| Houston2013 | 70.86 ± 1.84 | 70.89 ± 1.59 | 68.30 ± 2.00 |
| Botswana | 78.92 ± 6.24 | 71.98 ± 9.28 | 76.02 ± 7.06 |
| Salinas | 49.50 ± 1.29 | 82.48 ± 5.09 | 34.74 ± 1.38 |
| KSC | 81.45 ± 2.05 | 64.36 ± 2.41 | 75.94 ± 2.54 |
| Washington DC Mall | 71.07 ± 8.67 | 86.84 ± 4.26 | 63.46 ± 10.02 |

</details>

<details>
<summary><b>Spatial partition diagram and sampling procedure</b></summary>

![The first two partitions of HanChuan and LongKou. The dark line marks the boundary and the yellow band excludes sample centers.](assets/paper/spatial_partition.png)

A straight line separates the two regions. We exclude sample centers from a yellow buffer whose width equals the projection of a 27×27 window onto the normal to the line.
We fix the test centers (teal) and resample the training (orange) and validation (purple) centers on the other side for each of five runs.

We exclude Indian Pines from this protocol because only 3 of its 16 classes remain in the test region.

</details>

## Pretrained Models

We provide one pretrained checkpoint per model for supervised adaptation.
The paper reports averages over five independent runs per model.

| Model | Objective | Checkpoint | Recipe |
|---|---|---|---|
| **HSI-SSM-JEPA** | Spatial structure matching | [HSI-SSM-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-SSM-JEPA.pt) | [SSM](configs/ssm.json) |
| **HSI-PLR-JEPA** | Pointwise latent regression | [HSI-PLR-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-PLR-JEPA.pt) | [PLR](configs/plr.json) |

[Download weights](https://github.com/Lonpic/HSI-JEPA/releases) · [Verify the files](checkpoints/README.md) · [Model guide](docs/model_zoo.md)

## Quick Start

Use the pretrained **HSI-SSM-JEPA** checkpoint to [fine-tune on Indian Pines](#single-scene-data) or [evaluate all nine scenes](#nine-scene-data). The single-scene example requires only this checkpoint and the two Indian Pines files.

### 1. Installation

Run the commands from the repository root.

```bash
conda env create -f environment.yml
conda activate hsi-jepa
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### 2. Download pretrained models

Download [HSI-SSM-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-SSM-JEPA.pt), save it in `checkpoints/` and verify it on the CPU.

```bash
python scripts/verify_checkpoints.py --model ssm
```

For **HSI-PLR-JEPA**, use [HSI-PLR-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-PLR-JEPA.pt) and `--model plr`. Change the checkpoint and output paths in the training commands accordingly.

### 3. Prepare datasets

Choose one option below. Set `--data-root` to the parent of the scene folders (`datasets/`). Replace `/path/to/datasets` with your path, quoting it if it contains spaces. Keep the original files alongside the generated caches.

#### Single-scene data

Download the Indian Pines [corrected image](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat) and [ground truth](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat) from the Hugging Face mirror. Place both files in `datasets/Indian/`.

```text
datasets/
└── Indian/
    ├── Indian_pines_corrected.mat
    └── Indian_pines_gt.mat
```

```bash
python prepare_data.py --data-root /path/to/datasets --datasets Indian
```

This creates `Indian_pchip_350_2500_128.mat` in the same folder. Continue to [single-scene fine-tuning](#single-scene-fine-tuning).

#### Nine-scene data

Follow the [data guide](docs/data.md) for Indian Pines, LongKou, HanChuan, HongHu, Houston2013, Botswana, Salinas, KSC and [Washington DC Mall](docs/data.md#washington-dc-mall). Washington DC Mall requires three files and `tifffile`.

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets evaluation
```

Once all nine caches are ready, go directly to [nine-scene evaluation](#nine-scene-evaluation).

### 4. Fine-tuning and evaluation

Both commands fine-tune for 300 epochs per scene and automatically evaluate the final model on the test set. The batch size limit is **512**. To resume an interrupted run, repeat the same command.

#### Single-scene fine-tuning

```bash
python finetune.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --dataset Indian --data-root /path/to/datasets --output runs/ssm_indian --batch-size 512 --gpu 0
```

The main outputs for Indian Pines are stored in `runs/ssm_indian/`.

```text
runs/ssm_indian/
├── latest.pt
├── metrics.json
├── test_predictions.npz
└── complete.json
```

The run is complete when `state` in `complete.json` reads `complete`. For test OA (%), check `overall_accuracy_pct` in `metrics.json`. The fine-tuned model is in `latest.pt` and the per-pixel predictions are in `test_predictions.npz`.

#### Nine-scene evaluation

This command runs each scene once using random pixel sampling and up to 20 training labels per class. Append `--dry-run` to preview the nine commands without starting training.

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling random --labels-per-class 20 --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
```

Each scene has its own folder under `runs/ssm/random/n20/split0/seed0/` with the same four outputs. The paper reports averages over five runs.

### 5. Additional options

<details>
<summary><b>Independent evaluation</b></summary>

To rerun the Indian Pines test, load the fine-tuned checkpoint and choose an empty output directory.

```bash
python evaluate.py --checkpoint runs/ssm_indian/latest.pt --data-root /path/to/datasets --output runs/ssm_indian_eval --batch-size 512 --gpu 0
```

</details>

<details>
<summary><b>Prepare all 12 datasets</b></summary>

Place all pretraining and evaluation files according to the [data guide](docs/data.md), including the [three Washington DC Mall files](docs/data.md#washington-dc-mall).

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets all
```

</details>

<details>
<summary><b>32-epoch workflow check</b></summary>

The [32-epoch check](docs/reproduction.md#workflow-check-and-resume) tests both stages of adaptation. It writes `smoke_complete.json`. You can then resume training to epoch 300.

</details>

<details>
<summary><b>Pretrain from scratch on all eight sources</b></summary>

```bash
python prepare_data.py --data-root /path/to/datasets --datasets LongKou,HanChuan,Botswana,HongHu,Loukia,Dioni,Berlin,Houston13
python pretrain.py --config configs/ssm.json --data-root /path/to/datasets --output runs/ssm_pretrain --gpu 0
```

The recipe uses 27×27 windows, 128 wavelength anchors, 3×3 patches and 80% random masking.
Each update draws 32 windows per source. Training takes 35 epochs, or 10,920 updates.
Use the [PLR recipe](configs/plr.json) for pointwise regression.

</details>

[Other label budgets and spatially disjoint sampling](docs/benchmarks.md#run-a-benchmark) · [Fixed-split example](docs/reproduction.md#eight-scene-example)

## Citation

[DOI 10.1109/JSTARS.2026.3769738](https://doi.org/10.1109/JSTARS.2026.3769738)

```bibtex
@article{chen_hsi_jepa,
  author  = {Chen, Jiehui and Chen, Yushi and Du, Qian},
  title   = {{HSI-JEPA}: Spectral--Spatial Latent Prediction for Hyperspectral Image Classification},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  doi     = {10.1109/JSTARS.2026.3769738}
}
```

## License

The [MIT License](LICENSE) covers the HSI-JEPA source code and both pretrained checkpoints (PLR and SSM).
