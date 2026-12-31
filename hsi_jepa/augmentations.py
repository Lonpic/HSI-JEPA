"""Spectral augmentations used by the two released pretraining paths."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def augment_hsi_patches(
    x: torch.Tensor,
    valid_mask=None,
    *,
    p_scale: float = 0.0,
    p_noise: float = 0.3,
    p_smooth: float = 0.1,
    p_dropout: float = 0.0,
    scale_min: float = 0.97,
    scale_max: float = 1.03,
    noise_sigma: float = 0.003,
) -> torch.Tensor:
    """Augment BCHW patches without introducing signal outside valid bands."""

    if not torch.is_floating_point(x):
        x = x.float()
    out = x
    batch, channels, _, _ = out.shape
    device, dtype = out.device, out.dtype
    band_mask = None
    valid_idx = None
    if valid_mask is not None:
        valid_mask = torch.as_tensor(valid_mask, device=device, dtype=dtype).flatten()
        if valid_mask.numel() != channels:
            raise ValueError(f"valid_mask length {valid_mask.numel()} != channels {channels}")
        band_mask = valid_mask.view(1, channels, 1, 1)
        valid_idx = torch.nonzero(valid_mask > 0.5, as_tuple=False).flatten()
        out = out * band_mask

    if p_scale > 0 and torch.rand((), device=device) < p_scale:
        scale = torch.empty(batch, 1, 1, 1, device=device, dtype=dtype).uniform_(scale_min, scale_max)
        out = out * scale
    if p_noise > 0 and torch.rand((), device=device) < p_noise:
        noise = torch.randn_like(out) * noise_sigma
        out = out + (noise if band_mask is None else noise * band_mask)
    if p_smooth > 0 and torch.rand((), device=device) < p_smooth and channels >= 3:
        if band_mask is None:
            padded = F.pad(out, (0, 0, 0, 0, 1, 1), mode="reflect")
            out = 0.25 * padded[:, :channels] + 0.5 * padded[:, 1:channels + 1] + 0.25 * padded[:, 2:]
        else:
            left = torch.cat([out[:, :1], out[:, :-1]], dim=1)
            right = torch.cat([out[:, 1:], out[:, -1:]], dim=1)
            mask_left = torch.cat([band_mask[:, :1], band_mask[:, :-1]], dim=1)
            mask_right = torch.cat([band_mask[:, 1:], band_mask[:, -1:]], dim=1)
            denom = 0.25 * mask_left + 0.5 * band_mask + 0.25 * mask_right
            out = (0.25 * left * mask_left + 0.5 * out * band_mask + 0.25 * right * mask_right)
            out = out / denom.clamp_min(1e-12) * band_mask
    if p_dropout > 0 and torch.rand((), device=device) < p_dropout and channels > 1:
        if valid_idx is None:
            drop_idx = torch.randint(channels, (batch,), device=device)
        elif valid_idx.numel():
            drop_idx = valid_idx[torch.randint(valid_idx.numel(), (batch,), device=device)]
        else:
            drop_idx = None
        if drop_idx is not None:
            scales = torch.empty(batch, device=device, dtype=dtype).uniform_(0.4, 0.8)
            mask = torch.ones(batch, channels, 1, 1, device=device, dtype=dtype)
            mask[torch.arange(batch, device=device), drop_idx] = scales.view(-1, 1, 1)
            out = out * mask
    out = out.clamp(0.0, 1.0)
    return out if band_mask is None else out * band_mask


def augment_spectra(
    x: torch.Tensor,
    valid_mask=None,
    *,
    p_scale: float = 0.0,
    p_noise: float = 0.3,
    p_smooth: float = 0.1,
    p_dropout: float = 0.1,
    scale_min: float = 0.97,
    scale_max: float = 1.03,
    noise_sigma: float = 0.003,
) -> torch.Tensor:
    """Augment BM spectra only inside the contiguous valid support."""

    if not torch.is_floating_point(x):
        x = x.float()
    out = x.clone()
    batch, channels = out.shape
    device, dtype = out.device, out.dtype
    if valid_mask is None:
        left, right = 0, channels
    else:
        valid = torch.as_tensor(valid_mask, device=device).flatten().bool()
        valid_idx = torch.where(valid)[0]
        if not valid_idx.numel():
            return out.clamp(0.0, 1.0)
        left, right = int(valid_idx[0]), int(valid_idx[-1]) + 1
    core = out[:, left:right]
    if p_scale > 0 and torch.rand((), device=device) < p_scale:
        core = core * torch.empty(batch, 1, device=device, dtype=dtype).uniform_(scale_min, scale_max)
    if p_noise > 0 and torch.rand((), device=device) < p_noise:
        core = core + torch.randn_like(core) * noise_sigma
    if p_smooth > 0 and torch.rand((), device=device) < p_smooth and core.size(1) >= 3:
        width = core.size(1)
        padded = F.pad(core.unsqueeze(1), (1, 1), mode="reflect").squeeze(1)
        core = 0.25 * padded[:, :width] + 0.5 * padded[:, 1:width + 1] + 0.25 * padded[:, 2:]
    if p_dropout > 0 and torch.rand((), device=device) < p_dropout and core.size(1) > 1:
        drop_idx = torch.randint(core.size(1), (batch,), device=device)
        scales = torch.empty(batch, device=device, dtype=dtype).uniform_(0.4, 0.8)
        core[torch.arange(batch, device=device), drop_idx] *= scales
    out[:, left:right] = core
    if valid_mask is not None:
        out *= torch.as_tensor(valid_mask, device=device, dtype=dtype).view(1, -1)
    return out.clamp(0.0, 1.0)
