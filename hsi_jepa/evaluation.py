"""Downstream full-scene evaluation used by both released finetune scripts."""

from __future__ import annotations

import numpy as np
import torch
from sklearn import metrics


@torch.no_grad()
def test_batch(
    model,
    image: np.ndarray,
    index: list[np.ndarray],
    batch_size: int,
    train_per_class: np.ndarray,
    valid_per_class: np.ndarray,
    halfsize: int,
):
    """Evaluate every held-out labelled pixel in deterministic batches."""

    test_indices = []
    true_labels = []
    for class_index, class_indices in enumerate(index):
        start = int(train_per_class[class_index] + valid_per_class[class_index])
        held_out = class_indices[start:]
        test_indices.append(held_out)
        true_labels.append(np.full(held_out.shape[0], class_index, dtype=np.int32))
    indices = np.concatenate(test_indices, axis=0)
    true_label = np.concatenate(true_labels, axis=0)
    original_length = int(indices.shape[0])
    if original_length == 0:
        raise ValueError("The downstream split has no held-out test samples")

    remainder = original_length % int(batch_size)
    if remainder:
        add_count = int(batch_size) - remainder
        rng = np.random.RandomState(0)
        sampled = rng.choice(original_length, add_count, replace=add_count > original_length)
        indices = np.concatenate([indices, indices[sampled]], axis=0)

    device = next(model.parameters()).device
    n_classes = len(index)
    probabilities = np.zeros((indices.shape[0], n_classes), dtype=np.float32)
    window_size = 2 * int(halfsize) + 1
    image_batch = np.zeros(
        (int(batch_size), window_size, window_size, image.shape[2]),
        dtype=np.float32,
    )
    for batch_index in range(indices.shape[0] // int(batch_size)):
        batch_indices = indices[
            batch_index * int(batch_size) : (batch_index + 1) * int(batch_size)
        ]
        for row_index, (row, col) in enumerate(batch_indices):
            image_batch[row_index] = image[
                row - halfsize : row + halfsize + 1,
                col - halfsize : col + halfsize + 1,
            ]
        inputs = torch.from_numpy(np.transpose(image_batch, (0, 3, 1, 2))).to(device)
        logits = model(inputs)
        if isinstance(logits, tuple):
            logits = logits[-1]
        probabilities[
            batch_index * int(batch_size) : (batch_index + 1) * int(batch_size)
        ] = torch.softmax(logits, dim=1).cpu().numpy()

    probabilities = probabilities[:original_length]
    predict_label = np.argmax(probabilities, axis=1)
    confusion = metrics.confusion_matrix(true_label, predict_label, labels=np.arange(n_classes))
    overall_accuracy = metrics.accuracy_score(true_label, predict_label)
    per_class_total = confusion.sum(axis=1)
    per_class_correct = np.diag(confusion)
    per_class_accuracy = np.divide(
        per_class_correct,
        per_class_total,
        out=np.zeros_like(per_class_correct, dtype=np.float64),
        where=per_class_total > 0,
    ) * 100.0
    average_accuracy = float(per_class_accuracy[per_class_total > 0].mean())
    predicted_total = confusion.sum(axis=0)
    sample_count = int(per_class_total.sum())
    expected = float(np.sum(per_class_total * predicted_total)) / max(1, sample_count * sample_count)
    kappa = (overall_accuracy - expected) / max(1e-12, 1.0 - expected) * 100.0
    return (
        per_class_accuracy,
        overall_accuracy * 100.0,
        average_accuracy,
        kappa,
        true_label,
        predict_label,
        np.concatenate(test_indices, axis=0),
        confusion,
        probabilities,
    )


@torch.no_grad()
def test_batch_gpu_scene(
    model,
    image: np.ndarray,
    index: list[np.ndarray],
    batch_size: int,
    train_per_class: np.ndarray,
    valid_per_class: np.ndarray,
    halfsize: int,
):
    """GPU-cached variant of :func:`test_batch` for one-card evaluation."""

    held_out = []
    labels = []
    for class_index, class_indices in enumerate(index):
        start = int(train_per_class[class_index] + valid_per_class[class_index])
        selected = class_indices[start:]
        held_out.append(selected)
        labels.append(np.full(selected.shape[0], class_index, dtype=np.int32))
    indices = np.concatenate(held_out, axis=0)
    true_label = np.concatenate(labels, axis=0)
    length = len(indices)
    if not length:
        raise ValueError("The downstream split has no held-out test samples")
    remainder = length % int(batch_size)
    if remainder:
        add_count = int(batch_size) - remainder
        rng = np.random.RandomState(0)
        sampled = rng.choice(length, add_count, replace=add_count > length)
        indices = np.concatenate([indices, indices[sampled]], axis=0)

    device = next(model.parameters()).device
    scene = torch.from_numpy(np.ascontiguousarray(np.transpose(image, (2, 0, 1)))).to(device)
    centers = torch.from_numpy(indices.astype(np.int64, copy=False))
    classes = len(index)
    probabilities = np.zeros((len(indices), classes), dtype=np.float32)
    delta = torch.arange(-halfsize, halfsize + 1, device=device)
    for start in range(0, len(indices), int(batch_size)):
        center = centers[start:start + int(batch_size)].to(device)
        yy = center[:, 0, None, None] + delta[None, :, None]
        xx = center[:, 1, None, None] + delta[None, None, :]
        patches = scene.permute(1, 2, 0)[yy, xx].permute(0, 3, 1, 2).contiguous()
        probabilities[start:start + len(center)] = torch.softmax(model(patches), dim=1).cpu().numpy()

    probabilities = probabilities[:length]
    predict_label = probabilities.argmax(axis=1)
    confusion = metrics.confusion_matrix(true_label, predict_label, labels=np.arange(classes))
    overall = metrics.accuracy_score(true_label, predict_label)
    totals = confusion.sum(axis=1)
    correct = np.diag(confusion)
    per_class = np.divide(correct, totals, out=np.zeros_like(correct, dtype=float), where=totals > 0) * 100.0
    predicted_totals = confusion.sum(axis=0)
    sample_count = int(totals.sum())
    expected = float(np.sum(totals * predicted_totals)) / max(1, sample_count * sample_count)
    kappa = (overall - expected) / max(1e-12, 1.0 - expected) * 100.0
    return (
        per_class,
        overall * 100.0,
        float(per_class[totals > 0].mean()),
        kappa,
        true_label,
        predict_label,
        np.concatenate(held_out, axis=0),
        confusion,
        probabilities,
    )
