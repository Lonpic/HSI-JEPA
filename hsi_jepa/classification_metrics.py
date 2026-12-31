"""Report-friendly classification metrics for HSI downstream experiments.

All percentage fields returned by this module are on the ``0..100`` scale.
HSI papers commonly call per-class recall "class accuracy"; both names are
kept in the structured output so that the convention is explicit.
"""

from __future__ import annotations

import json
from typing import Sequence

import numpy as np


# Class order follows the integer ground-truth labels (background label 0 is
# excluded). The spatial test set can omit entire classes.
DATASET_CLASS_NAMES: dict[str, tuple[str, ...]] = {
    "washingtondcmall": ("Roof", "Street", "Path", "Grass", "Trees", "Water", "Shadow"),
    "indian": (
        "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
        "Grass-pasture", "Grass-trees", "Grass-pasture-mowed",
        "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill",
        "Soybean-clean", "Wheat", "Woods",
        "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers",
    ),
    "longkou": (
        "Corn", "Cotton", "Sesame", "Broad-leaf soybean",
        "Narrow-leaf soybean", "Rice", "Water", "Roads and houses",
        "Mixed weed",
    ),
    "hanchuan": (
        "Strawberry", "Cowpea", "Soybean", "Sorghum", "Water spinach",
        "Watermelon", "Greens", "Trees", "Grass", "Red roof",
        "Gray roof", "Plastic", "Bare soil", "Road", "Bright object",
        "Water",
    ),
    "houston13": (
        "Healthy grass", "Stressed grass", "Synthetic grass", "Trees",
        "Soil", "Water", "Residential", "Commercial", "Road", "Highway",
        "Railway", "Parking Lot 1", "Parking Lot 2", "Tennis Court",
        "Running Track",
    ),
    "botswana": (
        "Water", "Hippo grass", "Floodplain grasses 1",
        "Floodplain grasses 2", "Reeds", "Riparian", "Firescar",
        "Island interior", "Acacia woodlands", "Acacia shrublands",
        "Acacia grasslands", "Short mopane", "Mixed mopane",
        "Exposed soils",
    ),
    "honghu": (
        "Red roof", "Road", "Bare soil", "Cotton", "Cotton firewood",
        "Rape", "Chinese cabbage", "Pakchoi", "Cabbage", "Tuber mustard",
        "Brassica parachinensis", "Brassica chinensis",
        "Small Brassica chinensis", "Lactuca sativa", "Celtuce",
        "Film covered lettuce", "Romaine lettuce", "Carrot", "White radish",
        "Garlic sprout", "Broad bean", "Tree",
    ),
    "salinas": (
        "Brocoli green weeds 1", "Brocoli green weeds 2", "Fallow",
        "Fallow rough plow", "Fallow smooth", "Stubble", "Celery",
        "Grapes untrained", "Soil vinyard develop",
        "Corn senesced green weeds", "Lettuce romaine 4wk",
        "Lettuce romaine 5wk", "Lettuce romaine 6wk",
        "Lettuce romaine 7wk", "Vinyard untrained",
        "Vinyard vertical trellis",
    ),
    "ksc": (
        "Scrub", "Willow swamp", "Cabbage palm hammock",
        "Cabbage palm/oak hammock", "Slash pine", "Oak/broadleaf hammock",
        "Hardwood swamp", "Graminoid marsh", "Spartina marsh",
        "Cattail marsh", "Salt marsh", "Mud flats", "Water",
    ),
}


DATASET_ALIASES = {
    "indianpines": "indian",
    "indian_pines": "indian",
    "ip": "indian",
    "whu-hi-longkou": "longkou",
    "whu_hi_longkou": "longkou",
    "lk": "longkou",
    "whu-hi-hanchuan": "hanchuan",
    "whu_hi_hanchuan": "hanchuan",
    "whu-hi-honghu": "honghu",
    "whu_hi_honghu": "honghu",
    "houston": "houston13",
    "houston_13": "houston13",
    "casi": "houston13",
    "dftc2013": "houston13",
    "salinas_valley": "salinas",
    "sv": "salinas",
}


def dataset_class_names(dataset: str, n_classes: int) -> list[str]:
    """Return canonical names when the class count agrees, else safe IDs."""

    key = str(dataset).strip().lower()
    key = DATASET_ALIASES.get(key, key)
    names = DATASET_CLASS_NAMES.get(key)
    if names is not None and len(names) == int(n_classes):
        return list(names)
    return [f"Class {class_id}" for class_id in range(1, int(n_classes) + 1)]


def confusion_from_predictions(
    truth: Sequence[int] | np.ndarray,
    prediction: Sequence[int] | np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Build a fixed-size confusion matrix from zero-based class indices."""

    truth_array = np.asarray(truth, dtype=np.int64).reshape(-1)
    prediction_array = np.asarray(prediction, dtype=np.int64).reshape(-1)
    if truth_array.shape != prediction_array.shape:
        raise ValueError("truth and prediction must have the same shape")
    classes = int(n_classes)
    if classes <= 0:
        raise ValueError("n_classes must be positive")
    if truth_array.size and (
        truth_array.min() < 0
        or prediction_array.min() < 0
        or truth_array.max() >= classes
        or prediction_array.max() >= classes
    ):
        raise ValueError("truth/prediction contains a class outside 0..n_classes-1")
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (truth_array, prediction_array), 1)
    return confusion


def classification_report_from_confusion(
    confusion_matrix: Sequence[Sequence[int]] | np.ndarray,
    dataset: str,
) -> dict:
    """Compute global and per-class metrics from a confusion matrix."""

    confusion = np.asarray(confusion_matrix, dtype=np.int64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError(f"confusion_matrix must be square, got {confusion.shape}")
    if confusion.shape[0] == 0 or np.any(confusion < 0):
        raise ValueError("confusion_matrix must be non-empty and non-negative")
    sample_count = int(confusion.sum())
    if sample_count == 0:
        raise ValueError("confusion_matrix contains no samples")

    n_classes = int(confusion.shape[0])
    names = dataset_class_names(dataset, n_classes)
    correct = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.int64)
    predicted = confusion.sum(axis=0).astype(np.int64)
    recall = np.divide(correct, support, out=np.zeros(n_classes), where=support > 0)
    precision = np.divide(correct, predicted, out=np.zeros(n_classes), where=predicted > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(n_classes),
        where=(precision + recall) > 0,
    )
    overall = float(correct.sum() / sample_count)
    expected = float(np.sum(support * predicted)) / float(sample_count * sample_count)
    kappa = (overall - expected) / max(1e-12, 1.0 - expected)
    weights = support.astype(np.float64) / sample_count

    per_class = []
    for index in range(n_classes):
        per_class.append(
            {
                "class_id": index + 1,
                "class_name": names[index],
                "class_accuracy_pct": float(recall[index] * 100.0),
                "precision_pct": float(precision[index] * 100.0),
                "recall_pct": float(recall[index] * 100.0),
                "f1_pct": float(f1[index] * 100.0),
                "support": int(support[index]),
                "predicted_support": int(predicted[index]),
                "correct": int(correct[index]),
            }
        )

    return {
        "schema_version": 1,
        "dataset": str(dataset),
        "n_classes": n_classes,
        "sample_count": sample_count,
        "overall_accuracy_pct": overall * 100.0,
        "represented_classes": int((support > 0).sum()),
        "average_accuracy_pct": float(recall[support > 0].mean() * 100.0),
        "kappa_pct": float(kappa * 100.0),
        "macro_precision_pct": float(precision[support > 0].mean() * 100.0),
        "macro_recall_pct": float(recall[support > 0].mean() * 100.0),
        "macro_f1_pct": float(f1[support > 0].mean() * 100.0),
        "weighted_f1_pct": float(np.sum(f1 * weights) * 100.0),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def print_classification_report(report: dict) -> None:
    """Print a readable table plus one machine-parseable JSON record."""

    print("[PER-CLASS TEST]")
    print(" ID  Class name                         Acc(%)  Prec(%)   Rec(%)    F1(%)  Support")
    for row in report["per_class"]:
        name = str(row["class_name"])
        if len(name) > 32:
            name = name[:29] + "..."
        print(
            f" {int(row['class_id']):>2d}  {name:<32} "
            f"{float(row['class_accuracy_pct']):>7.2f} "
            f"{float(row['precision_pct']):>8.2f} "
            f"{float(row['recall_pct']):>8.2f} "
            f"{float(row['f1_pct']):>8.2f} "
            f"{int(row['support']):>8d}"
        )
    print(
        "[PER-CLASS MACRO] "
        f"Precision={report['macro_precision_pct']:.2f}% "
        f"Recall/AA={report['macro_recall_pct']:.2f}% "
        f"F1={report['macro_f1_pct']:.2f}% "
        f"Weighted-F1={report['weighted_f1_pct']:.2f}%"
    )
    print("[FINAL CLASS METRICS] " + json.dumps(report, ensure_ascii=False, separators=(",", ":")))
