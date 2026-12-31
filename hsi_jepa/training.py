"""Shared optimization helpers for the released JEPA training paths."""

from __future__ import annotations

import torch
from .objective import validate_sbgr_multiplier


def _compute_task_grads(loss, params, retain_graph):
    grads = torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
    fixed = []
    for g, p in zip(grads, params):
        if g is None:
            fixed.append(torch.zeros_like(p))
        else:
            fixed.append(g)
    return fixed


def grads_cosine(grads_a, grads_b, eps=1e-12):
    dot = torch.zeros((), device=grads_a[0].device)
    norm_a = torch.zeros_like(dot)
    norm_b = torch.zeros_like(dot)
    for grad_a, grad_b in zip(grads_a, grads_b):
        a = grad_a.detach().float().reshape(-1)
        b = grad_b.detach().float().reshape(-1)
        dot += torch.dot(a, b)
        norm_a += torch.dot(a, a)
        norm_b += torch.dot(b, b)
    return float((dot / (norm_a.sqrt() * norm_b.sqrt() + eps)).item())


def pairwise_grad_cos(task_grads, task_names, eps=1e-12):
    """
    task_grads: list of gradient-lists, length = T
    task_names: list of names, length = T
    Returns:
      pairs: list of (name_i, name_j, cos_ij)
      summary: dict with conflict_ratio, mean_negative_cosine, min_cos, mean_cos
    """
    T = len(task_grads)
    pairs = []
    cos_vals = []
    neg_vals = []
    neg_cnt = 0
    tot = 0

    for i in range(T):
        for j in range(i + 1, T):
            ci = grads_cosine(task_grads[i], task_grads[j], eps=eps)
            pairs.append((task_names[i], task_names[j], ci))
            cos_vals.append(ci)
            tot += 1
            if ci < 0:
                neg_cnt += 1
                neg_vals.append(ci)

    if tot == 0:
        summary = dict(
            conflict_ratio=0.0,
            mean_negative_cosine=0.0,
            min_cos=0.0,
            mean_cos=0.0,
            num_negative_pairs=0.0,
            num_pairs=0.0,
        )
    else:
        min_cos = float(min(cos_vals))
        mean_cos = float(sum(cos_vals) / len(cos_vals))
        mean_negative_cosine = float(sum(neg_vals) / len(neg_vals)) if neg_vals else 0.0
        summary = dict(
            conflict_ratio=float(neg_cnt / tot),
            mean_negative_cosine=mean_negative_cosine,
            min_cos=min_cos,
            mean_cos=mean_cos,
            num_negative_pairs=float(neg_cnt),
            num_pairs=float(tot),
        )
    return pairs, summary


def cosine_matrix_summary(C: torch.Tensor) -> dict:
    if C.ndim != 2 or C.size(0) != C.size(1):
        raise ValueError(f"expected square cosine matrix, got {tuple(C.shape)}")
    T = int(C.size(0))
    if T < 2:
        return dict(
            conflict_ratio=0.0,
            mean_negative_cosine=0.0,
            min_cos=0.0,
            mean_cos=0.0,
            num_negative_pairs=0.0,
            num_pairs=0.0,
        )
    idx = torch.triu_indices(T, T, offset=1, device=C.device)
    vals = C[idx[0], idx[1]].detach().float()
    neg = vals[vals < 0]
    return dict(
        conflict_ratio=float((vals < 0).float().mean().item()),
        mean_negative_cosine=float(neg.mean().item()) if int(neg.numel()) > 0 else 0.0,
        min_cos=float(vals.min().item()),
        mean_cos=float(vals.mean().item()),
        num_negative_pairs=float(int(neg.numel())),
        num_pairs=float(int(vals.numel())),
    )


def _flatten_task_grads(task_grads):
    """
    task_grads: list[T] of list[P] where each inner tensor matches params[p].
    Returns:
      flat: [D, T]
      shapes: parameter shapes
      sizes: flattened sizes per parameter
    """
    if len(task_grads) == 0:
        raise ValueError("task_grads must be non-empty")
    ref = task_grads[0]
    shapes = [tuple(g.shape) for g in ref]
    sizes = [int(g.numel()) for g in ref]
    cols = []
    for grads in task_grads:
        cols.append(torch.cat([g.reshape(-1) for g in grads], dim=0))
    flat = torch.stack(cols, dim=1)
    return flat, shapes, sizes


def _unflatten_merged_grad(flat_grad, shapes, sizes):
    grads = []
    offset = 0
    for shape, size in zip(shapes, sizes):
        grads.append(flat_grad[offset:offset + size].view(shape))
        offset += size
    return grads


def infer_shared_param_indices(task_grads, eps=1e-12, min_active=2):
    """
    Select params that receive non-trivial gradients from at least min_active datasets.
    This keeps dataset-specific adapters out of HERA geometry.
    """
    if len(task_grads) == 0:
        return []
    P = len(task_grads[0])
    indices = []
    for k in range(P):
        active = 0
        for grads in task_grads:
            g = grads[k]
            if g is not None and torch.linalg.vector_norm(g.detach().float()) > eps:
                active += 1
        if active >= min_active:
            indices.append(k)
    return indices


def merge_nonshared_param(task_grads, k, eps=1e-12):
    """
    Average a non-shared parameter only over datasets that produced a nonzero grad.
    This avoids shrinking per-dataset adapters by the total dataset count.
    """
    active = []
    for grads in task_grads:
        g = grads[k]
        if g is not None and torch.linalg.vector_norm(g.detach().float()) > eps:
            active.append(g)
    if len(active) == 0:
        return torch.zeros_like(task_grads[0][k])
    out = active[0].clone()
    for g in active[1:]:
        out = out + g
    return out / float(len(active))


def sbgr_merge(
    task_grads,
    task_names=None,
    eps: float = 1e-12,
    correction_multiplier: float = 1.0,
):
    """
    SBGR: Spherical Bisector Gradient Reconciliation.

    Performs one symmetric reconciliation step for conflicting unit source
    directions on the hypersphere, then restores the average gradient scale.
    Only the bisector correction is scaled. Older recipes use 1.0.
    """
    correction_multiplier = validate_sbgr_multiplier(correction_multiplier)
    T = len(task_grads)
    if T == 1:
        return task_grads[0], {"sbgr/T": 1.0, "sbgr/correction_multiplier": correction_multiplier}

    P = len(task_grads[0])
    shared_indices = infer_shared_param_indices(task_grads, eps=eps, min_active=2)
    if len(shared_indices) == 0:
        shared_indices = list(range(P))

    selected = [[grads[k] for k in shared_indices] for grads in task_grads]
    flat, shapes, sizes = _flatten_task_grads(selected)

    G = flat.detach().float()
    device = G.device
    T = G.shape[1]

    norms = torch.linalg.vector_norm(G, dim=0).clamp_min(eps)
    U = G / norms.view(1, T)

    C = (U.t() @ U).clamp(-1.0, 1.0)

    V_cols = []
    for i in range(T):
        vi = U[:, i].clone()

        for j in range(T):
            if i == j:
                continue

            cij = C[i, j]
            rho = torch.clamp(-cij, min=0.0)

            if float(rho.item()) <= 0.0:
                continue

            bij = U[:, i] + U[:, j]
            bij_norm = torch.linalg.vector_norm(bij)

            if float(bij_norm.item()) < 1e-6:
                continue

            bij = bij / bij_norm.clamp_min(eps)
            correction = rho / max(1, T - 1)
            if correction_multiplier != 1.0:
                correction = correction * correction_multiplier
            vi = vi + correction * bij

        vi = vi / torch.linalg.vector_norm(vi).clamp_min(eps)
        V_cols.append(vi)

    V = torch.stack(V_cols, dim=1)

    scale = norms.mean()
    merged_flat = scale * V.mean(dim=1)

    merged_selected = _unflatten_merged_grad(
        merged_flat.to(dtype=flat.dtype),
        shapes,
        sizes,
    )

    final_grads = [None for _ in range(P)]
    for idx, k in enumerate(shared_indices):
        final_grads[k] = merged_selected[idx]

    shared_set = set(shared_indices)
    for k in range(P):
        if k not in shared_set:
            final_grads[k] = merge_nonshared_param(task_grads, k, eps=eps)

    C_after = (V.t() @ V).clamp(-1.0, 1.0)
    before = cosine_matrix_summary(C)
    after = cosine_matrix_summary(C_after)

    metrics = {
        "sbgr/T": float(T),
        "sbgr/correction_multiplier": correction_multiplier,
        "sbgr/shared_params": float(len(shared_indices)),
        "sbgr/conflict_ratio_before": float(before["conflict_ratio"]),
        "sbgr/mean_negative_cosine_before": float(before["mean_negative_cosine"]),
        "sbgr/min_cos_before": float(before["min_cos"]),
        "sbgr/mean_cos_before": float(before["mean_cos"]),
        "sbgr/conflict_ratio_after": float(after["conflict_ratio"]),
        "sbgr/mean_negative_cosine_after": float(after["mean_negative_cosine"]),
        "sbgr/min_cos_after": float(after["min_cos"]),
        "sbgr/mean_cos_after": float(after["mean_cos"]),
        "sbgr/mean_grad_norm": float(norms.mean().item()),
        "sbgr/merged_norm": float(torch.linalg.vector_norm(merged_flat).item()),
    }
    metrics["sbgr/update_norm_ratio"] = float(
        metrics["sbgr/merged_norm"] / max(metrics["sbgr/mean_grad_norm"], eps)
    )

    if task_names is not None:
        for i, name in enumerate(task_names):
            key = str(name).replace("/", "_")
            metrics[f"sbgr_ds/{key}/grad_norm"] = float(norms[i].item())

    return final_grads, metrics
