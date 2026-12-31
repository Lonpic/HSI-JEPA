# 实验设置

[English](benchmarks.md) · [首页结果](../README_zh.md#实验结果) · [数据准备](data.md)

以下为论文中每类使用 20 个训练标注时的结果。每次实验对各景等权平均，表中列出五次实验的均值 ± 样本标准差。

## 随机像素划分

九个场景均按类别随机抽取训练像素。每类训练标注从 5 个增加到 10、15 和 20 个时，验证集和测试集保持不变。
Indian Pines 的 Oats 类最多使用 15 个训练标注。

| 模型 | OA（%） | AA（%） | κ × 100 |
|---|---:|---:|---:|
| HSI-PLR-JEPA | 95.17 ± 0.30 | 95.96 ± 0.12 | 94.34 ± 0.37 |
| **HSI-SSM-JEPA** | **96.37 ± 0.54** | **96.94 ± 0.36** | **95.70 ± 0.63** |

[九景分类结果](../README_zh.md#逐景结果) · [对比四档标注数](../README_zh.md#随机像素划分)

## 空间隔离测试

分界线两侧的黄色缓冲带内不选取样本中心，确保 27×27 的训练窗口和验证窗口都不与测试窗口重叠。
下图展示 HanChuan 和 LongKou 的前两次划分，测试中心保持不变，训练和验证中心在分界线另一侧重新抽取。

![HanChuan 与 LongKou 的分界线、缓冲带及样本中心分布](../assets/paper/spatial_partition.png)

Indian Pines 的测试集仅覆盖 16 类中的 3 类，因此只统计其余八景。
AA 只对测试集中出现的类别取平均。

| 模型 | OA（%） | AA（%） | κ × 100 |
|---|---:|---:|---:|
| HSI-PLR-JEPA | 67.60 ± 2.43 | 66.47 ± 3.64 | 60.68 ± 3.06 |
| **HSI-SSM-JEPA** | **72.34 ± 0.63** | **74.27 ± 0.93** | **66.36 ± 0.78** |

[查看各景 OA、AA 和 κ](../README_zh.md#空间隔离划分)

## 运行新测试

准备好[数据](data.md)和[预训练权重](../checkpoints/README.md)后，任选一条命令运行一次测试。
在命令末尾加 `--dry-run` 可预览各景的微调命令。

```bash
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling random --labels-per-class 20 --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
python scripts/run_downstream.py --checkpoint checkpoints/HSI-SSM-JEPA.pt --sampling disjoint --data-root /path/to/datasets --output runs/ssm --batch-size 512 --gpu 0
```

只测试单景时可加 `--datasets KSC`。使用 PLR 时，将权重文件换成 `HSI-PLR-JEPA.pt`，输出目录换成 `runs/plr`。
[单景微调与九景评测](../README_zh.md#4-微调与评估) · [训练设置](reproduction.md#downstream)
