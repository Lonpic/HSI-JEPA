"""Exact selected definitions from the local paper MAE implementation."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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


class VisionTransformer(nn.Module):
    def __init__(self, img_size=27, patch_size=3,
                 in_chans=None, hid_chans=128, stem_out_chans=128, post_out_chans=128,
                 num_centers=64,
                 ds_names: list[str] | None = None,
                 post_in_chans_by_ds: dict[str, int] | None = None,
                 stem_out_norm="ln",
                 stem_out_bias=False,
                 stem_attn_mode="signed_alpha",
                 stem_signed_alpha=1.0,
                 stem_learnable_alpha=False,
                 wvs_center_min=400.0/3000.0,
                 wvs_center_max=2500.0/3000.0,
                 stem_local_bias=False,
                 stem_local_beta=30.0/3000.0,
                 srf_min_nm: float = 400.0,
                 srf_max_nm: float = 1000.0,
                 srf_num_anchors: int = 64,
                 srf_sigma_scale: float = 1.0,
                 srf_merge_duplicates: bool = False,
                 embed_dim=128, depth=6, num_heads=8, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0, norm_layer=nn.LayerNorm, stem_mode: str = "interp", post_mode: str = "none"):
        super().__init__()

        self.stem_mode = stem_mode
        self.post_mode = post_mode
        fixed_stem_out_chans = int(stem_out_chans)
        if stem_mode == "none":
            if in_chans is None:
                raise ValueError("stem_mode='none' requires in_chans")
            self.stem = nn.Identity()
            stem_out_chans = int(in_chans)

        elif stem_mode == "interp":  # C
            self.stem = WavelengthLinearInterpUnifier(
                c_out=fixed_stem_out_chans,
                center_min=wvs_center_min,
                center_max=wvs_center_max,
            )
            stem_out_chans = fixed_stem_out_chans

        elif stem_mode == "pchip":
            self.stem = WavelengthPCHIPMaskedUnifier(
                c_out=fixed_stem_out_chans,
                center_min=wvs_center_min,
                center_max=wvs_center_max,
                zero_invalid=True,
            )
            stem_out_chans = fixed_stem_out_chans

        elif stem_mode == "srf":
            self.stem = SRFForwardUnifier(
                c_out=srf_num_anchors,
                anchor_min_nm=srf_min_nm,
                anchor_max_nm=srf_max_nm,
                sigma_scale=srf_sigma_scale,
                merge_duplicates=srf_merge_duplicates,
            )
            stem_out_chans = srf_num_anchors

        elif stem_mode == "dimunify":  # A
            self.stem = WavelengthConditionedSpectralUnifier(
                c_out=hid_chans,
                token_dim=64,
                num_centers=num_centers,
                out_norm_type=stem_out_norm,
                attn_mode=stem_attn_mode,
                signed_alpha=stem_signed_alpha,
                learnable_alpha=stem_learnable_alpha,
                use_out_bias=stem_out_bias,
                center_min=wvs_center_min,
                center_max=wvs_center_max,
                use_local_bias=stem_local_bias,
                local_beta=stem_local_beta,
            )
            stem_out_chans = hid_chans

        elif stem_mode == "pca":
            self.stem = PCASpectralUnifier(
                c_out=hid_chans,
                out_norm_type=stem_out_norm,
                use_out_bias=stem_out_bias,
                whiten=False
            )
            stem_out_chans = hid_chans

        else:
            raise ValueError(f"Unknown stem_mode={stem_mode}")

        # ----- post: none/shared/shared_perdsbn/per_ds_conv -----
        if post_mode == "none":
            self.post = nn.Identity()
        elif post_mode == "shared":
            # keep your current ablation: shared conv + shared BN
            self.post = SharedPostConv(hid_chans=stem_out_chans, post_out_chans=post_out_chans)
        elif post_mode == "shared_perdsbn":
            if ds_names is None or len(ds_names) == 0:
                raise ValueError("post_mode=shared_perdsbn requires non-empty ds_names")
            self.post = PostSharedConvPerDatasetBN(
                hid_chans=stem_out_chans,
                post_out_chans=post_out_chans,
                ds_names=ds_names,
            )
        elif post_mode == "per_ds_conv":
            if ds_names is None or len(ds_names) == 0:
                raise ValueError("post_mode=per_ds_conv requires non-empty ds_names")
            if stem_mode == "none":
                if post_in_chans_by_ds is None:
                    if in_chans is None:
                        raise ValueError("post_mode=per_ds_conv with stem_mode=none requires post_in_chans_by_ds or in_chans")
                    post_in_chans_by_ds = {ds: int(in_chans) for ds in ds_names}
                missing = [ds for ds in ds_names if ds not in post_in_chans_by_ds]
                if missing:
                    raise ValueError(f"post_in_chans_by_ds missing datasets: {missing}")
                adapter_in_chans_by_ds = {ds: int(post_in_chans_by_ds[ds]) for ds in ds_names}
            else:
                adapter_in_chans_by_ds = {ds: int(stem_out_chans) for ds in ds_names}
            self.post = PostPerDatasetConvBN(
                in_chans_by_ds=adapter_in_chans_by_ds,
                post_out_chans=post_out_chans,
                ds_names=ds_names,
            )
        else:
            raise ValueError(f"Unknown post_mode={post_mode}")

        if post_mode == "none":
            patch_in_chans = stem_out_chans
        else:
            patch_in_chans = post_out_chans

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=patch_in_chans, embed_dim=embed_dim)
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

    def forward(self, x, wvs: torch.Tensor, ds_name: str, masks=None):
        if self.stem_mode in ["interp", "pchip", "pca", "srf"]:
            x = self.stem(x, wvs, ds_name)
        elif self.stem_mode == "dimunify":
            x = self.stem(x, wvs)
        elif self.stem_mode == "none":
            x = self.stem(x)
        else:
            raise ValueError(f"Unknown stem_mode={self.stem_mode}")

        # post call
        if self.post_mode in ["shared_perdsbn", "per_ds_conv"]:
            x = self.post(x, ds_name)
        else:
            x = self.post(x)

        x = self.patch_embed(x)   # (B,N,embed_dim)
        D = x.size(-1)
        x = x + self.pos_embed
        if masks is not None:
            x = x.gather(1, masks.unsqueeze(-1).expand(-1, -1, D))
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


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


@dataclass
class MaskCfg:
    Gh: int
    Gw: int
    enc_block_h: int = 4
    enc_block_w: int = 4
    pred_block_h: int = 2
    pred_block_w: int = 2
    num_pred_masks: int = 2
    separate_ctx_pred: bool = False
    allow_pred_overlap: bool = False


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
            enc_lists.append(pred_idx.new_tensor(enc_idx, dtype=torch.long))
            pred_lists.append(pred_idx.new_tensor(pred_idx, dtype=torch.long))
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


def patchify_chw_images(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    x: (B, C, H, W) -> (B, N, patch_size*patch_size*C), row-major patches.
    The flattened patch order is (local_y, local_x, channel), which is also used
    by patch_band_valid_vector().
    """
    if x.dim() != 4:
        raise ValueError(f"patchify_chw_images expects BCHW, got {tuple(x.shape)}")
    B, C, H, W = x.shape
    p = int(patch_size)
    if H % p != 0 or W % p != 0:
        raise ValueError(f"H,W must be divisible by patch_size={p}, got H={H}, W={W}")
    gh, gw = H // p, W // p
    return x.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1).reshape(B, gh * gw, p * p * C)


def patch_band_valid_vector(valid_mask: torch.Tensor, patch_size: int, *, device, dtype) -> torch.Tensor:
    """
    valid_mask: (C,) -> (patch_size*patch_size*C,), aligned with patchify_chw_images.
    Used for offline PCHIP where invalid output anchors should not dominate MSE.
    """
    vm = valid_mask.to(device=device, dtype=dtype).flatten()
    p = int(patch_size)
    return vm.view(1, -1).expand(p * p, -1).reshape(p * p * int(vm.numel()))


def normalize_mae_target(target: torch.Tensor, valid_vec: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """
    Per-patch target normalization. If valid_vec is provided, invalid channels
    are excluded from mean/variance and left at zero after normalization.
    """
    if valid_vec is None:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, unbiased=False, keepdim=True)
        return (target - mean) / (var + eps).sqrt()

    w = valid_vec.to(device=target.device, dtype=target.dtype).view(1, 1, -1)
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (target * w).sum(dim=-1, keepdim=True) / denom
    var = (((target - mean) * w).pow(2).sum(dim=-1, keepdim=True) / denom).clamp_min(0.0)
    return ((target - mean) / (var + eps).sqrt()) * w


def masked_mae_mse(pred: torch.Tensor, target: torch.Tensor, valid_vec: torch.Tensor | None = None) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"MAE pred/target shape mismatch: pred={tuple(pred.shape)} target={tuple(target.shape)}")
    err = (pred - target).pow(2)
    if valid_vec is None:
        return err.mean()
    w = valid_vec.to(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    denom = (w.sum() * pred.shape[0] * pred.shape[1]).clamp_min(1.0)
    return (err * w).sum() / denom


class MAEDecoder(nn.Module):
    """
    MAE decoder, deliberately separate from VisionTransformerPredictor.

    It uses shared decoder blocks but per-dataset reconstruction heads, because
    raw HSI channel counts differ across datasets.  The checkpoint stores this
    module under key 'decoder', never under 'predictor'.
    """
    def __init__(
        self,
        *,
        num_patches: int,
        embed_dim: int,
        decoder_embed_dim: int,
        depth: int,
        num_heads: int,
        patch_dim_by_ds: dict[str, int],
        shared_reconstruction_head: bool = False,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        self.num_patches = int(num_patches)
        self.embed_dim = int(embed_dim)
        self.decoder_embed_dim = int(decoder_embed_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.patch_dim_by_ds = {str(k): int(v) for k, v in patch_dim_by_ds.items()}
        self.shared_reconstruction_head = bool(shared_reconstruction_head)

        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        trunc_normal_(self.mask_token, std=0.02)

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, decoder_embed_dim), requires_grad=False)
        gh = int(np.sqrt(self.num_patches))
        self.decoder_pos_embed.data.copy_(
            torch.from_numpy(get_2d_sincos_pos_embed(decoder_embed_dim, gh, cls_token=False)).float().unsqueeze(0)
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, num_heads, mlp_ratio, qkv_bias, None, drop_rate, attn_drop_rate, dpr[i], norm_layer=norm_layer)
            for i in range(depth)
        ])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        if self.shared_reconstruction_head:
            patch_dims = sorted(set(self.patch_dim_by_ds.values()))
            if len(patch_dims) != 1:
                raise ValueError(
                    "--mae_shared_reconstruction_head requires identical patch dimensions; "
                    f"got {self.patch_dim_by_ds}"
                )
            self.reconstruction_head = nn.Linear(decoder_embed_dim, patch_dims[0], bias=True)
            self.reconstruction_heads = None
        else:
            self.reconstruction_head = None
            self.reconstruction_heads = nn.ModuleDict({
                ds: nn.Linear(decoder_embed_dim, patch_dim, bias=True)
                for ds, patch_dim in self.patch_dim_by_ds.items()
            })
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x_vis: torch.Tensor, masks_vis: torch.Tensor, masks_pred: torch.Tensor, ds_name: str) -> torch.Tensor:
        B, S_vis, _ = x_vis.shape
        if not self.shared_reconstruction_head and ds_name not in self.reconstruction_heads:
            raise KeyError(f"MAE decoder has no reconstruction head for dataset '{ds_name}'.")
        x = self.decoder_embed(x_vis)
        Dd = x.size(-1)

        pos = self.decoder_pos_embed.expand(B, -1, -1)
        vis_pos = pos.gather(1, masks_vis.unsqueeze(-1).expand(-1, -1, Dd))
        pred_pos = pos.gather(1, masks_pred.unsqueeze(-1).expand(-1, -1, Dd))

        x = x + vis_pos
        mask_tokens = self.mask_token.expand(B, pred_pos.size(1), -1) + pred_pos
        x = torch.cat([x, mask_tokens], dim=1)
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x_mask = x[:, S_vis:, :]
        if self.shared_reconstruction_head:
            return self.reconstruction_head(x_mask)
        return self.reconstruction_heads[ds_name](x_mask)


class MAEHSI(nn.Module):
    def __init__(self, input_cfg: ModelInputCfg, mask_cfg: MaskCfg,
                 ds_names: list[str], patch_dim_by_ds: dict[str, int],
                 post_in_chans_by_ds: dict[str, int] | None = None,
                 wvs_center_min: float = 400.0/3000.0,
                 wvs_center_max: float = 2500.0/3000.0,
                 stem_local_bias: bool = False,
                 stem_local_beta: float = 30.0/3000.0,
                 stem_out_chans: int = 128,
                 stem_out_norm: str = "ln",
                 stem_out_bias: bool = False,
                 stem_attn_mode: str = "signed_alpha",
                 stem_signed_alpha: float = 1.0,
                 stem_learnable_alpha: bool = False,
                 srf_min_nm: float = 400.0,
                 srf_max_nm: float = 1000.0,
                 srf_num_anchors: int = 64,
                 srf_sigma_scale: float = 1.0,
                 srf_merge_duplicates: bool = False,
                 stem_mode: str = "interp",
                 post_mode: str = "none",
                 decoder_embed_dim: int = 192,
                 decoder_depth: int = 3,
                 decoder_num_heads: int = 8,
                 shared_reconstruction_head: bool = False):
        super().__init__()
        self.input_cfg = input_cfg
        self.mask_cfg = mask_cfg
        self.patch_dim_by_ds = {str(k): int(v) for k, v in patch_dim_by_ds.items()}
        self.decoder_embed_dim = int(decoder_embed_dim)
        self.decoder_depth = int(decoder_depth)
        self.decoder_num_heads = int(decoder_num_heads)
        self.shared_reconstruction_head = bool(shared_reconstruction_head)

        self.encoder = VisionTransformer(
            ds_names=ds_names,
            img_size=input_cfg.windowsize,
            patch_size=input_cfg.vit_patch_size,
            in_chans=input_cfg.in_chans,
            hid_chans=input_cfg.hid_chans,
            stem_out_chans=stem_out_chans,
            post_out_chans=input_cfg.post_out_chans,
            num_centers=input_cfg.num_centers,
            post_in_chans_by_ds=post_in_chans_by_ds,
            stem_out_norm=stem_out_norm,
            stem_out_bias=stem_out_bias,
            stem_attn_mode=stem_attn_mode,
            stem_signed_alpha=stem_signed_alpha,
            stem_learnable_alpha=stem_learnable_alpha,
            wvs_center_min=wvs_center_min,
            wvs_center_max=wvs_center_max,
            stem_local_bias=stem_local_bias,
            stem_local_beta=stem_local_beta,
            srf_min_nm=srf_min_nm,
            srf_max_nm=srf_max_nm,
            srf_num_anchors=srf_num_anchors,
            srf_sigma_scale=srf_sigma_scale,
            srf_merge_duplicates=srf_merge_duplicates,
            embed_dim=input_cfg.embed_dim,
            depth=input_cfg.enc_depth,
            num_heads=input_cfg.num_heads,
            stem_mode=stem_mode,
            post_mode=post_mode,
        )
        num_patches = mask_cfg.Gh * mask_cfg.Gw
        self.decoder = MAEDecoder(
            num_patches=num_patches,
            embed_dim=input_cfg.embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            patch_dim_by_ds=self.patch_dim_by_ds,
            shared_reconstruction_head=self.shared_reconstruction_head,
        )
        self.masker = RandomTokenMasker(mask_cfg.Gh, mask_cfg.Gw, mask_ratio=0.6)

    def set_mask_ratio(self, r: float):
        self.masker.mask_ratio = float(r)

    def sample_masks(self, B: int):
        return self.masker.sample(B)

    def forward_encoder(self, imgs, wvs: torch.Tensor, masks_enc, ds_name: str):
        return self.encoder(imgs, wvs, ds_name, masks_enc)

    def forward_decoder(self, z_vis: torch.Tensor, masks_enc: torch.Tensor, masks_pred: torch.Tensor, ds_name: str):
        return self.decoder(z_vis, masks_enc, masks_pred, ds_name)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        return patchify_chw_images(imgs, self.input_cfg.vit_patch_size)

    def patch_valid_vector(self, valid_mask: torch.Tensor, *, device, dtype) -> torch.Tensor:
        return patch_band_valid_vector(valid_mask, self.input_cfg.vit_patch_size, device=device, dtype=dtype)

    def decoder_cfg(self) -> dict:
        return {
            "decoder_embed_dim": int(self.decoder_embed_dim),
            "decoder_depth": int(self.decoder_depth),
            "decoder_num_heads": int(self.decoder_num_heads),
            "shared_reconstruction_head": bool(self.shared_reconstruction_head),
            "patch_dim_by_ds": {k: int(v) for k, v in self.patch_dim_by_ds.items()},
        }
