#!/usr/bin/env python3
"""Fine-tune a released spatial HSI-JEPA checkpoint for HSI classification."""

from __future__ import annotations

import argparse
from .common import *
from .record_finetune import Recorder
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .classification_metrics import classification_report_from_confusion, print_classification_report
from .data_read import readdata, validate_dataset_files, canonical_dataset_name
from .evaluation import test_batch, test_batch_gpu_scene
from .finetune_protocol import add_protocol_arguments, resolve_protocol
from .models_hsi_jepa import VisionTransformer, VisionTransformerPredictor


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stop_after", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampling", choices=("random", "disjoint"), default=argparse.SUPPRESS)
    parser.add_argument("--benchmark_split", type=int, choices=range(5), default=argparse.SUPPRESS)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--type", choices=["none"], default="none")
    parser.add_argument("--train_num_perclass", type=int, default=20)
    parser.add_argument("--val_num", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=300)
    add_protocol_arguments(parser)
    parser.add_argument("--lr_head", type=float, default=8e-4)
    parser.add_argument("--lr_pred", type=float, default=8e-5)
    parser.add_argument("--lr_post", type=float, default=5e-4)
    parser.add_argument("--weight_decay_head", type=float, default=5e-4)
    parser.add_argument("--weight_decay_pred", type=float, default=1e-5)
    parser.add_argument("--weight_decay_post", type=float, default=1e-5)
    parser.add_argument("--pool", choices=["mean", "center", "gauss"], default="gauss")
    parser.add_argument("--gauss_sigma", type=float)
    parser.add_argument("--final_eval", choices=["last"], default="last")
    parser.add_argument("--use_offline_pchip", action="store_true")
    parser.add_argument("--offline_pchip_tag", default="350_2500_128")
    parser.add_argument("--norm_mode", choices=["band_percentile_minmax"], default="band_percentile_minmax")
    parser.add_argument("--p_low", type=float, default=1.0)
    parser.add_argument("--p_high", type=float, default=99.0)
    parser.add_argument("--gpu_data_cache", action="store_true")
    parser.add_argument("--gpu_full_test_cache", action="store_true")
    return resolve_protocol(parser, parser.parse_args(argv))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dataset_key(dataset: str) -> str:
    return canonical_dataset_name(dataset)


def infer_post_domains(encoder_state: dict[str, torch.Tensor]) -> list[str]:
    prefix, suffix = "post.conv1.", ".weight"
    domains = {
        key[len(prefix):-len(suffix)]
        for key in encoder_state
        if key.startswith(prefix) and key.endswith(suffix)
    }
    if not domains:
        raise ValueError("Checkpoint does not contain per-dataset post adapters")
    return sorted(domains)


@torch.no_grad()
def initialize_target_adapter(encoder: VisionTransformer, target: str, sources: list[str]) -> None:
    """Initialize a new target adapter from source-domain parameter means."""

    post = encoder.post
    for name in ("conv1", "conv2"):
        module_dict = getattr(post, name)
        module_dict[target].weight.copy_(torch.stack([module_dict[src].weight for src in sources]).mean(0))
        module_dict[target].bias.copy_(torch.stack([module_dict[src].bias for src in sources]).mean(0))
    for name in ("bn1", "bn2"):
        module_dict = getattr(post, name)
        module_dict[target].weight.copy_(torch.stack([module_dict[src].weight for src in sources]).mean(0))
        module_dict[target].bias.copy_(torch.stack([module_dict[src].bias for src in sources]).mean(0))
        module_dict[target].running_mean.zero_()
        module_dict[target].running_var.fill_(1.0)
        module_dict[target].num_batches_tracked.zero_()
    print(f"[adapter] initialized {target} from mean of {sources}")


def set_target_adapter_trainable(encoder: VisionTransformer, target: str, trainable: bool) -> None:
    for parameter in encoder.post.parameters():
        parameter.requires_grad = False
    if trainable:
        for name in ("conv1", "conv2", "bn1", "bn2"):
            for parameter in getattr(encoder.post, name)[target].parameters():
                parameter.requires_grad = True


class MLPHead(nn.Module):
    def __init__(self, dimension: int, classes: int):
        super().__init__()
        self.fc1 = nn.Linear(dimension, dimension)
        self.act = nn.GELU()
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(dimension, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(self.act(self.fc1(x))))


def gaussian_weights(height: int, width: int, sigma: float, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    distance = (yy - (height - 1) / 2.0).square() + (xx - (width - 1) / 2.0).square()
    weights = torch.exp(-distance / (2.0 * max(float(sigma), 1e-3) ** 2))
    return (weights / weights.sum().clamp_min(1e-12)).reshape(1, height * width, 1)


def pool_tokens(tokens: torch.Tensor, mode: str, weights: torch.Tensor | None, center: int) -> torch.Tensor:
    if mode == "gauss":
        return (tokens * weights).sum(dim=1)
    if mode == "center":
        return tokens[:, center]
    return tokens.mean(dim=1)


class Classifier(nn.Module):
    def __init__(self, encoder, predictor, head, domain, pool, weights, center):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.head = head
        self.domain = domain
        self.pool = pool
        self.register_buffer("pool_weights", weights, persistent=False)
        self.center = center

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.encoder(images, None, self.domain)
        tokens = self.predictor.forward_adapt(tokens)
        return self.head(pool_tokens(tokens, self.pool, self.pool_weights, self.center))


def metrics_from_predictions(prediction: np.ndarray, truth: np.ndarray, classes: int) -> tuple[float, float, float]:
    confusion = np.zeros((classes, classes), dtype=np.int64)
    for true, pred in zip(truth, prediction):
        confusion[int(true), int(pred)] += 1
    overall = float((prediction == truth).mean())
    class_total = confusion.sum(axis=1)
    per_class = np.divide(
        np.diag(confusion), class_total,
        out=np.zeros(classes, dtype=np.float64), where=class_total > 0,
    )
    expected = float(np.sum(confusion.sum(0) * class_total)) / max(1, int(confusion.sum()) ** 2)
    kappa = (overall - expected) / max(1e-12, 1.0 - expected)
    return overall, float(per_class[class_total > 0].mean()), kappa


def tensor_batches(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    *,
    shuffle: bool,
):
    order = torch.randperm(len(images), device=images.device) if shuffle else torch.arange(len(images), device=images.device)
    for start in range(0, len(images), batch_size):
        index = order[start:start + batch_size]
        yield images.index_select(0, index), labels.index_select(0, index)


class IdentityPredictor(nn.Module):
    def forward_adapt(self,x_all_tokens):
        return x_all_tokens


def main() -> None:
    args = parse_args()
    if (Path(args.output)/"complete.json").exists():
        raise FileExistsError("Completed output directory; choose a new --output.")
    if args.ft_mode != 'staged' or args.stage1_epochs != 30 or args.epochs != 300:
        raise ValueError('This entry reproduces the main staged30+270 protocol.')
    set_seed(args.seed)
    if not args.use_offline_pchip:
        raise ValueError("The release finetune path requires --use_offline_pchip")
    validate_dataset_files([args.dataset], require_offline_pchip=True, offline_pchip_tag=args.offline_pchip_tag)
    checkpoint_path = Path(args.ckpt)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    device = torch.device("cuda:0" if has_cuda else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    objective=checkpoint.get("pretrain_objective","jepa")
    assert objective in ("jepa","mae")
    is_mae=objective=="mae"
    encoder_state = checkpoint.get("encoder")
    predictor_state = checkpoint.get("predictor")
    config = checkpoint.get("input_cfg")
    if encoder_state is None or (predictor_state is None and not is_mae) or not config:
        raise ValueError("Checkpoint must contain encoder, predictor, and input_cfg")

    domain = dataset_key(args.dataset)
    source_domains = infer_post_domains(encoder_state)
    append_adapter = domain not in source_domains
    model_domains = source_domains + ([domain] if append_adapter else [])

    data = readdata(
        args.type,
        args.dataset,
        int(config["windowsize"]),
        args.train_num_perclass,
        args.val_num,
        getattr(args, "benchmark_split", 0),
        sampling=getattr(args, "sampling", None),
        use_offline_pchip=True,
        offline_pchip_tag=args.offline_pchip_tag,
        norm_mode=args.norm_mode,
        p_low=args.p_low,
        p_high=args.p_high,
    )
    train_images, train_labels, val_images, val_labels = data[:4]
    train_per_class, valid_per_class, _, _, all_indices, full_image = data[4:10]
    train_images = torch.from_numpy(np.transpose(train_images, (0, 3, 1, 2))).float()
    train_labels = torch.from_numpy(train_labels).long()
    val_images = torch.from_numpy(np.transpose(val_images, (0, 3, 1, 2))).float()
    val_labels = torch.from_numpy(val_labels).long()
    classes = int(train_labels.max().item()) + 1
    input_channels = int(train_images.shape[1])
    print(f"[data] dataset={domain} train={len(train_images)} val={len(val_images)} classes={classes}")

    ds_meta = checkpoint.get("ds_meta", {})
    channels_by_domain = {
        name: int(ds_meta.get(name, {}).get("in_chans", input_channels))
        for name in model_domains
    }
    channels_by_domain[domain] = input_channels
    encoder = VisionTransformer(
        img_size=int(config["windowsize"]),
        patch_size=int(config["vit_patch_size"]),
        in_chans=input_channels,
        post_out_chans=int(config["post_out_chans"]),
        ds_names=model_domains,
        post_in_chans_by_ds=channels_by_domain,
        embed_dim=int(config["embed_dim"]),
        depth=int(config["enc_depth"]),
        num_heads=int(config["num_heads"]),
    ).to(device)
    incompatible = encoder.load_state_dict(encoder_state, strict=not append_adapter)
    if append_adapter:
        unexpected = list(incompatible.unexpected_keys)
        allowed_missing = {
            f"post.{name}.{domain}.{field}"
            for name in ("conv1", "conv2", "bn1", "bn2")
            for field in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")
        }
        actual_missing = set(incompatible.missing_keys)
        if unexpected or not actual_missing.issubset(allowed_missing):
            raise RuntimeError(f"Unexpected checkpoint mismatch: missing={actual_missing}, unexpected={unexpected}")
        initialize_target_adapter(encoder, domain, source_domains)
    predictor = VisionTransformerPredictor(
        num_patches=(int(config["windowsize"]) // int(config["vit_patch_size"])) ** 2,
        embed_dim=int(config["embed_dim"]),
        predictor_embed_dim=int(config["pred_embed_dim"]),
        depth=int(config["pred_depth"]),
        num_heads=int(config["num_heads"]),
    ).to(device)
    if is_mae:
        # Preserve the paired head-initialization RNG sequence; this unused
        # predictor has no state loaded and is discarded before optimization.
        predictor=IdentityPredictor().to(device)
    else:
        predictor.load_state_dict(predictor_state, strict=True)
    head = MLPHead(int(config["embed_dim"]), classes).to(device)

    for parameter in encoder.parameters():
        parameter.requires_grad = False
    for parameter in predictor.parameters():
        parameter.requires_grad = args.ft_mode == "joint"
    set_target_adapter_trainable(encoder, domain, append_adapter)
    grid = int(config["windowsize"]) // int(config["vit_patch_size"])
    sigma = args.gauss_sigma if args.gauss_sigma is not None else max(grid, grid) / 6.0
    weights = gaussian_weights(grid, grid, sigma, device) if args.pool == "gauss" else None
    center = (grid // 2) * grid + grid // 2

    parameter_groups = []
    target_post_parameters = [parameter for parameter in encoder.post.parameters() if parameter.requires_grad]
    if target_post_parameters:
        parameter_groups.append({"name": "post", "params": target_post_parameters,
                                 "lr": args.lr_post, "weight_decay": args.weight_decay_post})
    parameter_groups.append({"name": "pred", "params": list(predictor.parameters()),
                             "lr": args.lr_pred, "weight_decay": args.weight_decay_pred})
    parameter_groups.append({"name": "head", "params": list(head.parameters()),
                             "lr": args.lr_head, "weight_decay": args.weight_decay_head})
    optimizer = torch.optim.AdamW(parameter_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print(f"[finetune] mode={args.ft_mode} stage1_epochs={args.stage1_epochs} epochs={args.epochs}")

    cache_on_gpu = args.gpu_data_cache and device.type == "cuda"
    if cache_on_gpu:
        train_images, train_labels = train_images.to(device), train_labels.to(device)
        val_images, val_labels = val_images.to(device), val_labels.to(device)
        train_loader = val_loader = None
    else:
        train_loader = DataLoader(TensorDataset(train_images, train_labels),
                                  batch_size=min(args.batch_size, len(train_images)), shuffle=True)
        val_loader = DataLoader(TensorDataset(val_images, val_labels),
                                batch_size=min(args.batch_size, len(val_images)), shuffle=False)

    recorder = Recorder(args.output)
    start_epoch = recorder.start(locals())
    for epoch in range(start_epoch + 1, args.epochs + 1):
        if args.ft_mode == "staged" and epoch == args.stage1_epochs + 1:
            for parameter in predictor.parameters():
                parameter.requires_grad = True
            for group in optimizer.param_groups:
                if group["name"] == "pred":
                    group["lr"] = args.lr_pred
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, args.epochs - args.stage1_epochs)
            )
            print(f"[stage] stage 2 starts at epoch {epoch}: predictor unfrozen")

        encoder.train(append_adapter)
        if not append_adapter:
            encoder.eval()
        predictor.train(epoch > args.stage1_epochs)
        head.train()
        phase = "joint" if epoch > args.stage1_epochs else "head_first"
        learning_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
        effective_pred_lr = learning_rates["pred"] if epoch > args.stage1_epochs else 0.0
        loss_sum = 0.0
        batches = tensor_batches(train_images, train_labels, args.batch_size, shuffle=True) if cache_on_gpu else train_loader
        batch_count = 0
        for images, labels in batches:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            tokens = encoder(images, None, domain)
            tokens = predictor.forward_adapt(tokens)
            logits = head(pool_tokens(tokens, args.pool, weights, center))
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item())
            batch_count += 1
        scheduler.step()

        encoder.eval()
        predictor.eval()
        head.eval()
        predictions, truths = [], []
        batches = tensor_batches(val_images, val_labels, args.batch_size, shuffle=False) if cache_on_gpu else val_loader
        with torch.no_grad():
            for images, labels in batches:
                images = images.to(device)
                tokens = predictor.forward_adapt(encoder(images, None, domain))
                logits = head(pool_tokens(tokens, args.pool, weights, center))
                predictions.append(logits.argmax(1).cpu().numpy())
                truths.append(labels.cpu().numpy())
        oa, aa, kappa = metrics_from_predictions(np.concatenate(predictions), np.concatenate(truths), classes)
        print(
            f"[EP {epoch:03d}/{args.epochs}] phase={phase} loss={loss_sum / max(1, batch_count):.4f} "
            f"OA={oa * 100:.2f}% AA={aa * 100:.2f}% Kappa={kappa:.4f} "
            f"lr_head={learning_rates['head']:.3e} lr_pred={effective_pred_lr:.3e}"
        )

        recorder.epoch(locals())
        if args.stop_after and epoch >= args.stop_after:
            recorder.smoke_finish(locals())
            return

    classifier = Classifier(encoder, predictor, head, domain, args.pool, weights, center).to(device).eval()
    evaluator = test_batch_gpu_scene if args.gpu_full_test_cache and device.type == "cuda" else test_batch
    result = evaluator(
        classifier,
        full_image,
        all_indices,
        args.batch_size,
        train_per_class,
        valid_per_class,
        (int(config["windowsize"]) - 1) // 2,
    )
    print(f"[FINAL TEST] OA={result[1]:.2f}% AA={result[2]:.2f}% Kappa={result[3]:.4f}")
    print_classification_report(classification_report_from_confusion(result[7], args.dataset))
    recorder.finish(locals())


if __name__ == "__main__":
    main()
