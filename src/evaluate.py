import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.dataset import ImageRecord, TBXrayDataset
from src.model import build_model
from src.train import choose_device


def choose_sensitivity_threshold(
    labels: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
    target_sensitivity: float,
) -> float:
    y_true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    positives = int(np.sum(y_true == 1))
    if positives == 0:
        raise ValueError("The tuning split contains no TB-positive cases.")
    candidates = np.unique(scores)
    candidates = np.append(candidates, np.nextafter(candidates.min(), -np.inf))
    valid = [
        float(threshold)
        for threshold in candidates
        if np.sum((scores >= threshold) & (y_true == 1)) / positives
        >= target_sensitivity
    ]
    return max(valid)


def bootstrap_auc_interval(
    labels: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    y_true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    attempts = 0
    while len(values) < samples and attempts < samples * 20:
        indices = rng.integers(0, len(y_true), size=len(y_true))
        sample_labels = y_true[indices]
        if len(np.unique(sample_labels)) == 2:
            values.append(float(roc_auc_score(sample_labels, scores[indices])))
        attempts += 1
    if len(values) < max(20, samples // 2):
        raise ValueError(
            f"Only {len(values)} valid bootstrap samples were produced."
        )
    tail = (1.0 - confidence_level) / 2.0
    return tuple(float(value) for value in np.quantile(values, [tail, 1.0 - tail]))


def classification_metrics(
    labels: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
    threshold: float,
    bootstrap_samples: int,
    confidence_level: float,
    seed: int,
) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(probabilities, dtype=np.float64)
    predictions = (scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError("Both classes are required for sensitivity and specificity.")
    auc_value = float(roc_auc_score(y_true, scores))
    ci_low, ci_high = bootstrap_auc_interval(
        y_true, scores, bootstrap_samples, confidence_level, seed
    )
    return {
        "threshold": float(threshold),
        "roc_auc": auc_value,
        "roc_auc_ci_95": [ci_low, ci_high],
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "confusion_matrix": {
            "labels": ["non_tb", "tb"],
            "rows_true_columns_predicted": matrix.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "sample_count": len(y_true),
    }


def _load_selected_tuning(config: dict[str, Any]) -> dict[str, Any]:
    path = Path(config["paths"]["outputs_dir"]) / "selected_tuning_predictions.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Training output is missing; run notebook 02 first: {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _predict_records(
    model: torch.nn.Module,
    records: list[ImageRecord],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[list[int], list[float], list[str]]:
    dataset = TBXrayDataset(
        records,
        image_size=config["models"]["image_size"],
        mean=config["models"]["imagenet_mean"],
        std=config["models"]["imagenet_std"],
        augment=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        pin_memory=device.type == "cuda",
    )
    labels: list[int] = []
    scores: list[float] = []
    paths: list[str] = []
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, batch_paths in loader:
            logits = model(images.to(device))
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
            labels.extend(batch_labels.tolist())
            paths.extend(batch_paths)
    return labels, scores, paths


def _save_roc_plot(
    labels: list[int],
    scores: list[float],
    metrics: dict[str, Any],
    output_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Model ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.scatter([0.30], [0.90], marker="*", s=120, color="red", label="WHO reference point")
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("Sensitivity")
    plt.title("Official validation split ROC curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def _save_missed_gallery(
    records: list[ImageRecord],
    labels: list[int],
    scores: list[float],
    threshold: float,
    output_path: Path,
    limit: int,
) -> None:
    missed = [
        (record, score)
        for record, label, score in zip(records, labels, scores)
        if label == 1 and score < threshold
    ][:limit]
    if not missed:
        return
    columns = min(4, len(missed))
    rows = (len(missed) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4 * rows))
    axes_array = np.asarray(axes).reshape(-1)
    for axis, (record, score) in zip(axes_array, missed):
        with Image.open(record.image_path) as image:
            axis.imshow(image.convert("RGB"), cmap="gray")
        axis.set_title(f"TB missed, probability={score:.3f}")
        axis.axis("off")
    for axis in axes_array[len(missed):]:
        axis.axis("off")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def evaluate_final_once(
    test_records: list[ImageRecord], config: dict[str, Any]
) -> dict[str, Any]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    guard_path = metrics_dir / "official_val_evaluation_started.json"
    result_path = metrics_dir / "official_val_metrics.json"
    selection_path = Path(config["paths"]["outputs_dir"]) / "selected_model.json"
    tuning_path = (
        Path(config["paths"]["outputs_dir"])
        / "selected_tuning_predictions.json"
    )
    checkpoint_path = Path(config["paths"]["checkpoints_dir"]) / "best_model.pt"
    if not selection_path.is_file() or not tuning_path.is_file():
        raise FileNotFoundError("Run notebook 02 before final test evaluation.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Selected model checkpoint is missing: {checkpoint_path}")
    if guard_path.exists() or result_path.exists():
        raise RuntimeError(
            "The official validation split has already entered final evaluation. "
            f"Guard file: {guard_path}. Do not rerun this evaluation."
        )
    guard_path.write_text(
        json.dumps({"status": "started"}, indent=2), encoding="utf-8"
    )
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    tuning = _load_selected_tuning(config)
    threshold = choose_sensitivity_threshold(
        tuning["labels"],
        tuning["probabilities"],
        config["evaluation"]["target_sensitivity"],
    )
    device = choose_device(config["training"]["device"])
    model, _ = build_model(selection["model_name"], pretrained=False)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    labels, scores, paths = _predict_records(
        model, test_records, config, device
    )
    metrics = classification_metrics(
        labels,
        scores,
        threshold,
        config["evaluation"]["bootstrap_samples"],
        config["evaluation"]["confidence_level"],
        config["project"]["seed"],
    )
    metrics["selected_model"] = selection
    metrics["tuning_sensitivity_target"] = config["evaluation"][
        "target_sensitivity"
    ]
    metrics["achieved_tuning_sensitivity"] = float(
        np.mean(
            np.asarray(tuning["probabilities"])[
                np.asarray(tuning["labels"]) == 1
            ]
            >= threshold
        )
    )
    metrics["test_image_paths"] = paths
    _save_roc_plot(
        labels,
        scores,
        metrics,
        Path(config["paths"]["figures_dir"]) / "roc_curve.png",
    )
    _save_missed_gallery(
        test_records,
        labels,
        scores,
        threshold,
        Path(config["paths"]["figures_dir"]) / "missed_tb_gallery.png",
        config["evaluation"]["missed_case_gallery_limit"],
    )
    temporary = result_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    temporary.replace(result_path)
    guard_path.write_text(
        json.dumps({"status": "completed", "result": str(result_path)}, indent=2),
        encoding="utf-8",
    )
    return metrics
