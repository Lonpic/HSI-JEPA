# Attribution and pending license review

This package extracts the project's spatial HSI-JEPA implementation and recorded
MAE control from its experiment snapshots. Existing source comments and attribution
are retained.

The architecture follows JEPA and ViT research. Retained gradient utilities
reference [PCGrad](https://github.com/tianheyu927/PCGrad) and
[CAGrad](https://github.com/Cranial-XIX/CAGrad). The local implementations and
their original attribution are retained in `hsi_jepa/gradient_merge.py`.

Python, PyTorch, NumPy, SciPy, scikit-learn and the optional tifffile reader
are external dependencies. Obtain original HSI datasets separately from their
providers. The [paper figures](assets/README.md) include comparisons with other
methods. This package excludes external classifiers' implementations and weights.

The final licensing review is pending with the project license. This notice does
not assert that all upstream code or datasets share one license.
