"""Spatial structure matching with source-specific nominal GSD weights.

The historical function name gsd_relation_loss is retained for checkpoint-era compatibility.
"""
import numpy as np
RADII_M = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0)

def build_kernels_numpy(gsds_m, grid_hw=(9, 9), patch_px=3, radii_m=RADII_M):
    """Return [S,K,K] source kernels and [K,K] shared kernel, float64.

    Each full source kernel has zero diagonal and total mass one. The shared
    control is the mean of those kernels, not a fitted or label-selected GSD.
    All kernels are renormalized again after gathering actual target indices.
    """
    g = np.asarray(gsds_m, dtype=np.float64).reshape(-1)
    r = np.asarray(radii_m, dtype=np.float64).reshape(-1)
    if not g.size or not np.isfinite(g).all() or (g <= 0).any():
        raise ValueError('All GSD values must be verified positive finite m/pixel.')
    if not r.size or not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError('Physical radii must be positive and finite.')
    if len(grid_hw) != 2 or min(grid_hw) < 1 or int(np.prod(grid_hw)) < 2:
        raise ValueError('grid_hw must contain at least two spatial tokens.')
    if not np.isfinite(patch_px) or patch_px <= 0:
        raise ValueError('patch_px must be positive and finite.')
    yy, xx = np.indices(grid_hw)
    xy = np.stack((yy, xx), axis=-1).reshape(-1, 2)
    pixel_dist = float(patch_px) * np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    ground_dist = g[:, None, None] * pixel_dist[None]
    kernels = np.exp(-ground_dist[..., None] / r).mean(axis=-1)
    k = xy.shape[0]
    kernels[:, np.arange(k), np.arange(k)] = 0.0
    mass = kernels.sum(axis=(1, 2), keepdims=True)
    if (mass <= np.finfo(np.float64).tiny).any():
        raise ValueError('Kernel underflow: check GSD units and physical radii.')
    kernels /= mass
    return kernels, kernels.mean(axis=0)


def make_torch_kernels(gsds_m, device, grid_hw=(9, 9), patch_px=3,
                       radii_m=RADII_M):
    """One-time setup; no training-time exponential kernels or teacher calls."""
    import torch
    kernels, shared = build_kernels_numpy(gsds_m, grid_hw, patch_px, radii_m)
    return (torch.as_tensor(kernels, dtype=torch.float32, device=device),
            torch.as_tensor(shared, dtype=torch.float32, device=device))


def _normalized_subkernel_numpy(kernel, target_idx):
    ids = np.asarray(target_idx)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError('target_idx must be a 1D integer array.')
    if ids.size < 2 or np.unique(ids).size != ids.size:
        raise ValueError('At least two distinct target positions are required.')
    if ids.min() < 0 or ids.max() >= kernel.shape[0]:
        raise ValueError('Target positions exceed the original spatial grid.')
    w = np.asarray(kernel, dtype=np.float64)[np.ix_(ids, ids)]
    mass = w.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError('No finite positive relation mass for these positions.')
    return w / mass


def relation_numpy(error, target_idx, kernel, feature_reduction='mean'):
    """Reference scalar and analytic gradient for one [N,D] residual array."""
    e = np.asarray(error, dtype=np.float64)
    if e.ndim != 2 or e.shape[0] != len(target_idx) or e.shape[1] == 0:
        raise ValueError('error must be [number_of_targets, latent_dim].')
    if feature_reduction not in ('mean', 'sum'):
        raise ValueError('feature_reduction must be mean or sum.')
    p = _normalized_subkernel_numpy(kernel, target_idx)
    divisor = e.shape[1] if feature_reduction == 'mean' else 1
    sq = (e * e).sum(axis=-1)
    pair_sq = np.maximum(sq[:, None] + sq[None] - 2 * (e @ e.T), 0.0)
    value = 0.5 * (p * pair_sq).sum() / divisor
    laplacian = np.diag(p.sum(axis=1)) - p
    gradient = 2 * laplacian @ e / divisor
    return float(value), gradient


def gsd_relation_loss(pred, target, target_idx, kernel, *,
                      feature_reduction='mean'):
    """Additional relation loss; add to your unchanged original JEPA loss.

    pred/target [B,N,D]; target_idx [B,N] long original-grid positions;
    kernel [K,K] or [B,K,K]. Uses O(B*N*N) pair storage, not O(B*N*N*D).
    Teacher and kernel are detached. Accumulation is FP32 under AMP.
    Validate semantic index correspondence once in the caller: no numerical
    function can infer whether IDs match the actual predictor output order.
    """
    import torch
    if pred.ndim != 3 or pred.shape != target.shape:
        raise ValueError('pred and target must share [B,N,D] shape.')
    b, n, d = pred.shape
    if n < 2 or d < 1 or tuple(target_idx.shape) != (b, n):
        raise ValueError('At least two targets and aligned [B,N] indices required.')
    if feature_reduction not in ('mean', 'sum'):
        raise ValueError('feature_reduction must match your original MSE.')
    if target_idx.dtype != torch.long:
        raise ValueError('target_idx must be torch.long, never silently cast floats.')
    if target_idx.device != pred.device or kernel.device != pred.device:
        raise ValueError('Move indices and cached kernels to the prediction device.')
    if kernel.ndim not in (2, 3) or kernel.shape[-1] != kernel.shape[-2]:
        raise ValueError('kernel must be [K,K] or [B,K,K].')
    if kernel.ndim == 3 and kernel.shape[0] != b:
        raise ValueError('Per-sample kernel batch dimension does not match pred.')
    with torch.autocast(device_type=pred.device.type, enabled=False):
        e = pred.float() - target.detach().float()
        k = kernel.detach().float()
        if k.ndim == 2:
            w = k[target_idx[:, :, None], target_idx[:, None, :]]
        else:
            batch_idx = torch.arange(b, device=pred.device)[:, None, None]
            w = k[batch_idx, target_idx[:, :, None], target_idx[:, None, :]]
        mass = w.sum(dim=(1, 2), keepdim=True)
        # Provided radii/GSD range has ample mass. A zero-mass sample contributes
        # zero relation penalty; log kernel mass in the initial real-batch probe.
        p = w / mass.clamp_min(1e-12)
        sq = e.square().sum(dim=-1)
        pair_sq = (sq[:, :, None] + sq[:, None, :]
                   - 2.0 * torch.bmm(e, e.transpose(1, 2))).clamp_min(0.0)
        divisor = d if feature_reduction == 'mean' else 1
        return (0.5 * (p * pair_sq).sum(dim=(1, 2)) / divisor).mean()


ssm_loss = gsd_relation_loss
