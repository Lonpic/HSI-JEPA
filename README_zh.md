<h1 align="center">HSI-JEPA</h1>
<p align="center"><b>用于高光谱图像分类的空谱潜表示预测</b></p>
<p align="center">Jiehui Chen · Yushi Chen · Qian Du</p>
<p align="center">
  <a href="https://doi.org/10.1109/JSTARS.2026.3769738">论文</a> ·
  <a href="https://github.com/Lonpic/HSI-JEPA/releases">预训练模型</a> ·
  <a href="#快速上手">快速上手</a> ·
  <a href="#引用">引用</a> ·
  <a href="README.md">English</a>
</p>

HSI-JEPA 探索了面向高光谱图像分类的潜空间空谱预测。我们在统一的预测框架下，研究了逐点潜表示回归与空间结构匹配对表征学习的影响。

## 方法

两种模型都根据窗口内可见的图像块，预测各个遮挡位置的特征向量。目标编码器接收完整、未经扰动的窗口，为每个位置提供目标向量。我们对上下文编码器的参数取指数移动平均，用来更新目标编码器。

![HSI-JEPA 联合预训练框架，包括共享波长锚点、上下文与目标分支、PLR 与 SSM 目标和 SBGR](assets/paper/pretraining.png)

**图 1(b)** 中，三个遮挡位置的预测向量（实心点）在潜空间中构成一个三角形，对应的目标向量（空心圆）构成另一个三角形。

- **HSI-PLR-JEPA** 逐点对齐两个三角形的对应顶点，最小化每个预测向量与目标向量之间的平方距离。
- **HSI-SSM-JEPA** 对齐两个三角形的对应有向边。对任意两个不同的遮挡位置，模型约束预测向量之差与目标向量之差在方向和大小上保持一致。整体平移预测三角形不会改变这一损失。

SSM 根据各数据源的地面采样距离（GSD），将图像块中心的像素间距换算为以米为单位的地面距离。多尺度核函数为地面距离较近的位置对赋予更大的权重。

[预训练框架矢量图](assets/paper/pretraining.pdf) · [公式与代码对应](docs/method.md)

### 多源联合预训练

我们将各源光谱重采样到 128 个共享波长锚点，用掩码标明各源的有效波长范围。
每次更新从八个数据源各抽取 32 个窗口，再通过球面角平分线梯度协调（SBGR）调整相互冲突的梯度方向，更新共享参数。

### 下游适配

监督适配期间，图像块嵌入层和共享编码器始终冻结。MLP 分类头训练 300 轮，预测器从第 31 轮开始更新。
对于预训练未见的场景，模型还会学习新的输入投影。

<details>
<summary><b>下游适配示意图（图 2）</b></summary>

![冻结 patch 嵌入和共享编码器，微调预测器，经高斯池化后送入 MLP 分类头](assets/paper/adaptation.png)

[下游适配矢量图](assets/paper/adaptation.pdf) · [训练与评估流程](docs/reproduction.md)

</details>

## 实验结果

### 随机像素划分

每次运行对九个场景的总体精度（OA，%）等权平均。下表给出五次运行的均值 ± 样本标准差。

| 每类训练标注数 | HSI-PLR-JEPA | HSI-SSM-JEPA |
|---:|---:|---:|
| 5 | 85.33 ± 0.81 | **87.87 ± 1.07** |
| 10 | 91.29 ± 0.67 | **93.60 ± 0.84** |
| 15 | 93.73 ± 0.56 | **95.40 ± 0.81** |
| 20 | 95.17 ± 0.30 | **96.37 ± 0.54** |

每类训练标注从 20 个减至 5 个时，SSM 相对 PLR 的九景宏平均 OA 优势从 **约 1.2 个百分点** 扩大到 **2.54 个百分点**。

**跨传感器迁移。** HSI-SSM-JEPA 在四个新场景上的宏平均 OA 达到 **96.78%**，其中 Indian Pines、Salinas 和 KSC 由 AVIRIS 采集，Washington DC Mall 由 HYDICE 采集。
这四个场景及两种传感器均未出现在预训练数据中。各景均冻结编码器，每类用 20 个训练标注进行监督适配。

验证标注单独计数。每类 20 个标注时，Indian Pines 的 Oats 类实际使用 15 个训练标注。
[查看图 4 的九种方法对比](assets/paper/label_budgets.pdf)

#### 逐景结果

<details open>
<summary><b>每类 20 个训练标注</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_zh_mobile.png">
  <img src="assets/paper/scenes_zh.png" alt="随机像素划分，每类 20 个训练标注下，HSI-PLR-JEPA 与 HSI-SSM-JEPA 在九个场景的 OA 均值和样本标准差。">
</picture>

[下载矢量图](assets/paper/scenes_zh.pdf)

<details>
<summary><b>查看每类 20 个标注时的九景 OA 数据表</b></summary>

| 场景 | HSI-PLR-JEPA | HSI-SSM-JEPA |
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

各景 OA 为五次运行的均值 ± 样本标准差，单位为 %。

</details>

</details>

<details>
<summary><b>每类 5 个训练标注</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_5_zh_mobile.png">
  <img src="assets/paper/scenes_5_zh.png" alt="随机像素划分，每类 5 个训练标注下，HSI-PLR-JEPA 与 HSI-SSM-JEPA 在九个场景的 OA 均值和样本标准差。">
</picture>

[下载矢量图](assets/paper/scenes_5_zh.pdf)

</details>

<details>
<summary><b>每类 10 个训练标注</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_10_zh_mobile.png">
  <img src="assets/paper/scenes_10_zh.png" alt="随机像素划分，每类 10 个训练标注下，HSI-PLR-JEPA 与 HSI-SSM-JEPA 在九个场景的 OA 均值和样本标准差。">
</picture>

[下载矢量图](assets/paper/scenes_10_zh.pdf)

</details>

<details>
<summary><b>每类 15 个训练标注</b></summary>

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/scenes_15_zh_mobile.png">
  <img src="assets/paper/scenes_15_zh.png" alt="随机像素划分，每类 15 个训练标注下，HSI-PLR-JEPA 与 HSI-SSM-JEPA 在九个场景的 OA 均值和样本标准差。">
</picture>

[下载矢量图](assets/paper/scenes_15_zh.pdf)

</details>

#### 分类图与局部放大

![Indian Pines、Salinas、HanChuan 和 Houston2013 四景的 A/B 局部放大与六种方法分类图](assets/paper/classification.png)

**图 3** 采用随机像素划分，每类使用 20 个训练标注。分类图和 A、B 两处局部放大图取自各方法共用的第一次划分。白色表示测试集以外的像素。下方统计图汇总了五次运行的结果。

[查看高清图 3](assets/paper/classification.pdf) · [图注说明](assets/README.md)

### 空间隔离划分

为避免下游训练或验证窗口与测试窗口共享像素，我们在八个场景上进行了空间隔离测试。
每类使用 20 个训练标注时，HSI-PLR-JEPA 和 HSI-SSM-JEPA 的八景宏平均 OA 分别为 **67.60%** 和 **72.34%**，均为五次运行的平均值。

<picture>
  <source media="(max-width: 650px)" srcset="assets/paper/disjoint_zh_mobile.png">
  <img src="assets/paper/disjoint_zh.png" alt="八个空间隔离场景的 PLR 与 SSM 总体精度均值和样本标准差。完整数值见下方数据表。">
</picture>

[下载矢量图](assets/paper/disjoint_zh.pdf) · [空间划分方法](docs/benchmarks_zh.md#空间隔离测试)

<details>
<summary><b>展开八景 OA、AA 和 κ 数据表</b></summary>

**HSI-PLR-JEPA**

| 场景 | OA（%） | AA（%） | κ × 100 |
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

| 场景 | OA（%） | AA（%） | κ × 100 |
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
<summary><b>空间划分示意图与采样方法</b></summary>

![HanChuan 和 LongKou 的前两次空间划分，黑线为分界线，黄色区域不选取样本中心](assets/paper/spatial_partition.png)

每景用一条直线分隔训练验证区和测试区。黄色缓冲带的宽度为 27×27 窗口在分界线法向上的投影宽度，带内不选取样本中心。
五次运行固定测试中心（青色），每次在另一侧重新抽取训练中心（橙色）和验证中心（紫色）。

Indian Pines 在该划分下的测试区仅覆盖 16 类中的 3 类，因此未计入空间隔离测试。

</details>

## 预训练模型

PLR 和 SSM 各提供一份预训练权重，供下游微调使用。论文结果汇总了每个模型的五次独立实验。

| 模型 | 预训练目标 | 权重文件 | 配置 |
|---|---|---|---|
| **HSI-SSM-JEPA** | 空间结构匹配 | [HSI-SSM-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-SSM-JEPA.pt) | [SSM](configs/ssm.json) |
| **HSI-PLR-JEPA** | 逐点潜表示回归 | [HSI-PLR-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-PLR-JEPA.pt) | [PLR](configs/plr.json) |

[下载权重](https://github.com/Lonpic/HSI-JEPA/releases) · [校验方法](checkpoints/README.md#中文说明) · [模型说明](docs/model_zoo.md)

## 快速上手

使用 **HSI-SSM-JEPA** 预训练权重，可选择[单景微调](#单景数据)或[九景评测](#九景数据)。单景示例只需这份权重及 Indian Pines 的图像和标签。

### 1. 安装环境

在仓库根目录运行以下命令。

```bash
conda env create -f environment.yml
conda activate hsi-jepa
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

### 2. 下载预训练模型

下载 [HSI-SSM-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-SSM-JEPA.pt)，放入 `checkpoints/`，在 CPU 上校验权重。

```bash
python scripts/verify_checkpoints.py --model ssm
```

如使用 **HSI-PLR-JEPA**，下载 [HSI-PLR-JEPA.pt](https://github.com/Lonpic/HSI-JEPA/releases/download/v0.2.0/HSI-PLR-JEPA.pt)，用 `--model plr` 校验，并相应修改训练命令中的权重路径和输出目录。

### 3. 准备数据

以下两种方式任选其一。`--data-root` 指向各场景文件夹的上级目录 `datasets/`。将 `/path/to/datasets` 换成实际路径，含空格时请加引号。生成缓存后请保留原始文件。

#### 单景数据

从 Hugging Face 镜像下载 Indian Pines 的[校正图像](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_corrected.mat)和[标签](https://huggingface.co/datasets/danaroth/indian_pines/resolve/main/Indian_pines_gt.mat)，放入 `datasets/Indian/`。

```text
datasets/
└── Indian/
    ├── Indian_pines_corrected.mat
    └── Indian_pines_gt.mat
```

```bash
python prepare_data.py --data-root /path/to/datasets --datasets Indian
```

同一目录下生成 `Indian_pchip_350_2500_128.mat` 后，即可开始[单景微调](#单景微调)。

#### 九景数据

按[数据目录说明](docs/data.md)准备 Indian Pines、LongKou、HanChuan、HongHu、Houston2013、Botswana、Salinas、KSC 和 [Washington DC Mall](docs/data.md#washington-dc-mall)。其中 Washington DC Mall 需要三个文件及 `tifffile`。

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets evaluation
```

九景缓存生成后，可直接运行[九景评测](#九景评测)。

### 4. 微调与评估

以下两条命令均对每景微调 300 轮，结束后自动在测试集上评估最终模型。批大小上限为 **512**。训练中断后，重新执行原命令即可续训。

#### 单景微调

```bash
python finetune.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --dataset Indian --data-root /path/to/datasets --output runs/ssm_indian --batch-size 512 --gpu 0
```

Indian Pines 的主要输出保存在 `runs/ssm_indian/`。

```text
runs/ssm_indian/
├── latest.pt
├── metrics.json
├── test_predictions.npz
└── complete.json
```

`complete.json` 中的 `state` 为 `complete` 表示运行成功。在 `metrics.json` 中查看 `overall_accuracy_pct`（测试集 OA，%）。`latest.pt` 保存微调后的模型，`test_predictions.npz` 保存逐像素预测结果。

#### 九景评测

以下命令采用随机像素划分，每类最多使用 20 个训练标注，每个场景各运行一次。末尾加 `--dry-run` 可预览九条命令，预览时不会启动训练。

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling random --labels-per-class 20 --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
```

在 `runs/ssm/random/n20/split0/seed0/` 下，每景各有一个子目录，包含与单景示例相同的四项主要输出。论文报告的是五次运行的平均结果。

### 5. 其他选项

<details>
<summary><b>独立评估</b></summary>

如需重新评估 Indian Pines，请加载微调后的权重，使用空目录保存评估结果。

```bash
python evaluate.py --checkpoint runs/ssm_indian/latest.pt --data-root /path/to/datasets --output runs/ssm_indian_eval --batch-size 512 --gpu 0
```

</details>

<details>
<summary><b>准备全部 12 个数据集</b></summary>

按照[数据目录说明](docs/data.md)准备全部预训练和评测数据，包括 [Washington DC Mall 的三个文件](docs/data.md#washington-dc-mall)。

```bash
python -m pip install tifffile
python prepare_data.py --data-root /path/to/datasets --datasets all
```

</details>

<details>
<summary><b>32 轮流程检查</b></summary>

[32 轮流程检查](docs/reproduction.md#workflow-check-and-resume)覆盖两个适配阶段。检查通过后会写入 `smoke_complete.json`，之后可继续训练到第 300 轮。

</details>

<details>
<summary><b>使用八个源从头预训练</b></summary>

```bash
python prepare_data.py --data-root /path/to/datasets --datasets LongKou,HanChuan,Botswana,HongHu,Loukia,Dioni,Berlin,Houston13
python pretrain.py --config configs/ssm.json --data-root /path/to/datasets --output runs/ssm_pretrain --gpu 0
```

每个输入窗口为 27×27，使用 128 个波长锚点、3×3 空间 patch 和 80% 随机遮挡。
每步从八个源各取 32 个窗口，共 35 轮、10,920 次更新。
逐点潜表示回归请使用 [PLR 配置](configs/plr.json)。

</details>

[其他标注数量与空间隔离测试](docs/benchmarks_zh.md#运行新测试) · [固定划分示例](docs/reproduction.md#eight-scene-example)

## 引用

[DOI 10.1109/JSTARS.2026.3769738](https://doi.org/10.1109/JSTARS.2026.3769738)

```bibtex
@article{chen_hsi_jepa,
  author  = {Chen, Jiehui and Chen, Yushi and Du, Qian},
  title   = {{HSI-JEPA}: Spectral--Spatial Latent Prediction for Hyperspectral Image Classification},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  doi     = {10.1109/JSTARS.2026.3769738}
}
```

## 许可证

HSI-JEPA 源代码和 PLR、SSM 两份预训练权重均采用 [MIT 许可证](LICENSE)。
