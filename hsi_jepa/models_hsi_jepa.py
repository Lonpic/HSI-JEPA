"""Spatial HSI-JEPA model used by the released experiment path."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def trunc_normal_(tensor, mean=0., std=1.):
    with torch.no_grad():
        size = tensor.shape
        tmp = tensor.new_empty(size + (4,)).normal_()
        valid = (tmp < 2) & (tmp > -2)
        ind = valid.max(-1, keepdim=True)[1]
        tensor.data.copy_(tmp.gather(-1, ind).squeeze(-1))
        tensor.data.mul_(std).add_(mean)
    return tensor


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=float)
    grid_w = np.arange(grid_size, dtype=float)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    return get_2d_sincos_pos_embed_from_grid(embed_dim, grid)


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        y, _ = self.attn(self.norm1(x))
        x = x + self.drop_path(y)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=27, patch_size=3, in_chans=128, embed_dim=128):
        super().__init__()
        assert img_size % patch_size == 0
        self.grid = img_size // patch_size
        self.num_patches = self.grid * self.grid
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class PostPerDatasetConvBN(nn.Module):
    def __init__(self, in_chans_by_ds: dict[str, int], post_out_chans: int, ds_names: list[str]):
        super().__init__()
        self.conv1 = nn.ModuleDict({
            ds: nn.Conv2d(int(in_chans_by_ds[ds]), post_out_chans, 1, 1, 0, bias=True) for ds in ds_names
        })
        self.conv2 = nn.ModuleDict({
            ds: nn.Conv2d(post_out_chans, post_out_chans, 1, 1, 0, bias=True) for ds in ds_names
        })

        self.bn1 = nn.ModuleDict({ds: nn.BatchNorm2d(post_out_chans) for ds in ds_names})
        self.bn2 = nn.ModuleDict({ds: nn.BatchNorm2d(post_out_chans) for ds in ds_names})

        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, ds_name: str) -> torch.Tensor:
        x = self.conv1[ds_name](x)
        x = self.bn1[ds_name](x)
        x = self.act(x)
        x = self.conv2[ds_name](x)
        x = self.bn2[ds_name](x)
        x = self.act(x)
        return x


class VisionTransformer(nn.Module):
    """Released encoder: offline PCHIP input plus per-dataset 1x1 adapter."""

    def __init__(self, img_size=27, patch_size=3, in_chans=None,
                 post_out_chans=128, ds_names: list[str] | None = None,
                 post_in_chans_by_ds: dict[str, int] | None = None,
                 embed_dim=128, depth=6, num_heads=8, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        if not ds_names:
            raise ValueError("ds_names must not be empty")
        if post_in_chans_by_ds is None:
            if in_chans is None:
                raise ValueError("post_in_chans_by_ds or in_chans is required")
            post_in_chans_by_ds = {ds: int(in_chans) for ds in ds_names}
        missing = [ds for ds in ds_names if ds not in post_in_chans_by_ds]
        if missing:
            raise ValueError(f"post_in_chans_by_ds missing datasets: {missing}")

        # Attribute/module names intentionally match the training checkpoint.
        self.stem_mode = "none"
        self.post_mode = "per_ds_conv"
        self.stem = nn.Identity()
        self.post = PostPerDatasetConvBN(post_in_chans_by_ds, post_out_chans, ds_names)
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=post_out_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        gh = int(np.sqrt(num_patches))
        self.pos_embed.data.copy_(torch.from_numpy(get_2d_sincos_pos_embed(embed_dim, gh, cls_token=False)).float().unsqueeze(0))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias, None, drop_rate, attn_drop_rate, dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.norm = norm_layer(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, wvs: torch.Tensor | None, ds_name: str, masks=None):
        del wvs  # spectra are already aligned by the offline PCHIP preprocessing
        x = self.post(self.stem(x), ds_name)
        x = self.patch_embed(x)   # (B,N,embed_dim)
        D = x.size(-1)
        x = x + self.pos_embed
        if masks is not None:
            x = x.gather(1, masks.unsqueeze(-1).expand(-1, -1, D))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class VisionTransformerPredictor(nn.Module):
    def __init__(self, num_patches, embed_dim=128, predictor_embed_dim=192, depth=3, num_heads=8,
                 mlp_ratio=4.0, qkv_bias=True, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        trunc_normal_(self.mask_token, std=0.02)

        self.predictor_pos_embed = nn.Parameter(torch.zeros(1, num_patches, predictor_embed_dim), requires_grad=False)
        gh = int(np.sqrt(num_patches))
        self.predictor_pos_embed.data.copy_(torch.from_numpy(get_2d_sincos_pos_embed(predictor_embed_dim, gh, cls_token=False)).float().unsqueeze(0))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.predictor_blocks = nn.ModuleList([
            Block(predictor_embed_dim, num_heads, mlp_ratio, qkv_bias, None, drop_rate, attn_drop_rate, dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.predictor_norm = norm_layer(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, masks_x, masks):
        B, S_ctx, D = x.shape
        x = self.predictor_embed(x)
        Dp = x.size(-1)

        ctxt_pos = self.predictor_pos_embed.expand(B, -1, -1).gather(1, masks_x.unsqueeze(-1).expand(-1, -1, Dp))
        x = x + ctxt_pos

        pred_pos = self.predictor_pos_embed.expand(B, -1, -1).gather(1, masks.unsqueeze(-1).expand(-1, -1, Dp))
        pred_tokens = self.mask_token.expand(B, pred_pos.size(1), -1) + pred_pos

        x = torch.cat([x, pred_tokens], dim=1)
        for blk in self.predictor_blocks:
            x = blk(x)
        x = self.predictor_norm(x)
        x = x[:, S_ctx:, :]
        return self.predictor_proj(x)

    def forward_adapt(self, x_all_tokens):
        """Transform all encoder tokens for downstream classification."""
        batch, tokens, _ = x_all_tokens.shape
        x = self.predictor_embed(x_all_tokens)
        x = x + self.predictor_pos_embed[:, :tokens].expand(batch, -1, -1)
        for block in self.predictor_blocks:
            x = block(x)
        return self.predictor_proj(self.predictor_norm(x))


@dataclass
class MaskCfg:
    Gh: int
    Gw: int


class RandomTokenMasker:
    def __init__(self, Gh: int, Gw: int, mask_ratio: float):
        self.Gh = Gh
        self.Gw = Gw
        self.N = Gh * Gw
        self.mask_ratio = float(mask_ratio)

    def sample(self, B: int):
        N = self.N
        S_pred = max(1, int(round(N * self.mask_ratio)))
        S_ctx = max(1, N - S_pred)
        enc_lists, pred_lists = [], []
        for _ in range(B):
            perm = torch.randperm(N)
            pred_idx = perm[:S_pred].sort().values
            enc_idx = perm[S_pred:S_pred + S_ctx].sort().values
            enc_lists.append(enc_idx.long())
            pred_lists.append(pred_idx.long())
        return enc_lists, pred_lists


@dataclass
class ModelInputCfg:
    windowsize: int
    vit_patch_size: int
    embed_dim: int
    num_heads: int
    enc_depth: int
    pred_depth: int
    pred_embed_dim: int
    in_chans: int
    hid_chans: int
    num_centers: int
    post_out_chans: int


class IJepaHSI(nn.Module):
    def __init__(self, input_cfg: ModelInputCfg, mask_cfg: MaskCfg,
                 ds_names: list[str],
                 post_in_chans_by_ds: dict[str, int] | None = None,
                 ema_momentum: float = 0.996):

        super().__init__()
        self.input_cfg = input_cfg
        self.mask_cfg = mask_cfg
        self.ema_momentum = ema_momentum

        self.encoder = VisionTransformer(
            ds_names=ds_names,
            img_size=input_cfg.windowsize,
            patch_size=input_cfg.vit_patch_size,
            in_chans=input_cfg.in_chans,
            post_out_chans=input_cfg.post_out_chans,
            post_in_chans_by_ds=post_in_chans_by_ds,
            embed_dim=input_cfg.embed_dim,
            depth=input_cfg.enc_depth,
            num_heads=input_cfg.num_heads,
        )

        Gh = mask_cfg.Gh
        Gw = mask_cfg.Gw
        num_patches = Gh * Gw
        self.predictor = VisionTransformerPredictor(
            num_patches=num_patches,
            embed_dim=input_cfg.embed_dim,
            predictor_embed_dim=input_cfg.pred_embed_dim,
            depth=input_cfg.pred_depth,
            num_heads=input_cfg.num_heads
        )

        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.target_encoder.eval()

        # masker
        self.masker = RandomTokenMasker(Gh, Gw, mask_ratio=0.6)  # ratio will be overwritten per call

    def set_mask_ratio(self, r: float):
        self.masker.mask_ratio = float(r)

    def sample_masks(self, B: int):
        return self.masker.sample(B)

    @torch.no_grad()
    def forward_target(self, imgs, wvs: torch.Tensor, masks_pred, ds_name: str):
        h_all = self.target_encoder(imgs, wvs, ds_name)        # (B, N, D)
        B, N, D = h_all.shape
        h = h_all.gather(1, masks_pred.unsqueeze(-1).expand(-1, -1, D))
        return h

    def forward_context(self, imgs, wvs: torch.Tensor, masks_enc, masks_pred, ds_name: str):
        z_ctxt = self.encoder(imgs, wvs, ds_name, masks_enc)
        z = self.predictor(z_ctxt, masks_enc, masks_pred)
        return z_ctxt, z

    @torch.no_grad()
    def ema_update(self):
        m = self.ema_momentum
        for p_q, p_k in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_k.data.mul_(m).add_((1. - m) * p_q.detach().data)
