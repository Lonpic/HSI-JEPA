# Third-party notices

The [MIT License](LICENSE) covers the original HSI-JEPA source code and both
pretrained checkpoints, `HSI-PLR-JEPA.pt` and `HSI-SSM-JEPA.pt`. The paper
and its figures, the original datasets, and third-party materials remain
subject to their respective terms.

The HSI-JEPA implementation and MAE control come from the project's experiment
snapshots. The original source comments and attributions are retained.

The architecture follows JEPA and ViT research. Retained gradient utilities
reference [PCGrad](https://github.com/tianheyu927/PCGrad) and
[CAGrad](https://github.com/Cranial-XIX/CAGrad). The local implementations and
their original attribution are retained in `hsi_jepa/gradient_merge.py`.

Python, PyTorch, NumPy, SciPy, scikit-learn and the optional tifffile reader
are external dependencies. Obtain original HSI datasets separately from their
providers. The [paper figures](assets/README.md) include comparisons with other
methods. This package excludes external classifiers' implementations and weights.
