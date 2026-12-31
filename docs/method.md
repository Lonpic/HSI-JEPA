# Method and code map

| Component | Implementation |
|---|---|
| Source adapters, context encoder, predictor, EMA target | `hsi_jepa/models_hsi_jepa.py` |
| Wavelength harmonization and support masks | `hsi_jepa/build_offline_pchip.py`, `hsi_jepa/hsi_wavelengths.py` |
| Context-only spectral response transformation | `hsi_jepa/augmentations.py` |
| PLR / pure SSM | `hsi_jepa/objective.py`, `hsi_jepa/ssm.py` |
| Balanced sampling and checkpointable iterators | `hsi_jepa/sampling.py` |
| SBGR with active-source private adapter handling | `hsi_jepa/training.py` |
| MAE reconstruction control and paired initialization | `hsi_jepa/paper_mae.py`, `hsi_jepa/initialization.py` |
| Frozen-encoder target adaptation | `hsi_jepa/finetune.py` |

Let predicted and detached target features at masked position i be p_i and t_i,
and let e_i = p_i − t_i. PLR minimizes the mean squared residual. SSM minimizes

`L_SSM = (1 / (2D)) Σ_ij W_ij ||e_i − e_j||²`,

averaged over samples. W is symmetric with zero diagonal and unit mass over each
sample's selected target positions. The kernel uses original token-grid coordinates,
3-pixel patch spacing, the source's nominal GSD, and six fixed ground-distance
scales: 0.25, 1, 4, 16, 64, and 256 metres.

The Gram implementation avoids allocating a pair-by-latent-dimension tensor.
The loss value and prediction gradient are tested against the literal pairwise
definition. Target features and kernel weights are detached. Pure SSM has no
gradient contribution from pointwise MSE, which is logged only as a diagnostic.
Constant residual offsets lie in SSM's nullspace.

Historical files call this objective `gsd` or `relation`. The published model name
is HSI-SSM-JEPA. GSD describes its weighting metadata. The historical function name
is retained as an alias for compatibility. The metadata describe nominal spatial
sampling and do not estimate the optical point-spread function.

The encoder has six Transformer layers, dimension 128, and eight heads. The
predictor has three layers and hidden dimension 192. The target EMA coefficient
is 0.996. The main model uses 81 spatial tokens and 65 masked targets. The encoder
and predictor outputs preserve the normalization placement of the recorded model.

## SBGR

[SBGR](../hsi_jepa/training.py) reconciles the shared parameter gradients of the eight sources.
For source $i$, write $u_i$ for its unit gradient direction. For a conflicting pair let
$b_{ij}=(u_i+u_j)/\|u_i+u_j\|$. Skip the pair when the bisector norm before normalization
is below $10^{-6}$. With $T$ sources the corrected direction before normalization is

$$
v_i = u_i + \frac{\alpha}{T-1}\sum_{j\ne i}\max(0,-u_i^\top u_j)\,b_{ij}.
$$

The code normalizes each $v_i$, averages these directions and multiplies by the mean
original gradient norm. An adapter private to one source keeps its active gradient.
The pretraining recipe records $\alpha$ as `condition.sbgr_correction_multiplier`.

[Formula test](../tests/test_release.py)

## Scope

This release is the spatial predictive line. Three-dimensional cube-token
SC-IsoReg experiments and the separate spectral band-selection pipeline are not
part of this package.
