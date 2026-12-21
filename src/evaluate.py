import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.dataset import ImageRecord, source_and_label
from src.duplicates import drop_duplicates
from src.train import (
    choose_device,
    load_predictions,
    load_selected_model,
    make_loader,
    predict,
    save_json,
    save_predictions,
)


def choose_sensitivity_threshold(
    labels: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    target_sensitivity: float,
) -> float:
    tb_scores = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    needed = int(np.ceil(target_sensitivity * len(tb_scores) - 1e-9))
    return float(tb_scores[needed - 1])


def tuning_threshold(config: dict[str, Any]) -> float:
    paths, labels, scores = load_predictions(
        Path(config["paths"]["metrics_dir"]) / "selected_tuning_predictions.csv"
    )
    from_tbx11k = np.array([source_and_label(path)[0] == "TBX11K" for path in paths])
    # The lower threshold keeps the sensitivity on both kinds of images.
    return min(
        choose_sensitivity_threshold(
            np.asarray(labels)[group],
            np.asarray(scores)[group],
            config["evaluation"]["tuning_sensitivity"],
        )
        for group in (from_tbx11k, ~from_tbx11k)
    )


def selected_model_hash(config: dict[str, Any]) -> str:
    path = Path(config["paths"]["checkpoints_dir"]) / "best_model.pt"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_auc_interval(
    labels: list[int],
    scores: list[float],
    samples: int,
    confidence_level: float,
    seed: int,
) -> list[float]:
    y_true = np.asarray(labels)
    y_score = np.asarray(scores)
    rng = np.random.default_rng(seed)
    values = []
    while len(values) < samples:
        indices = rng.integers(0, len(y_true), size=len(y_true))
        if len(np.unique(y_true[indices])) == 2:
            values.append(roc_auc_score(y_true[indices], y_score[indices]))
    tail = (1.0 - confidence_level) / 2.0
    return [float(value) for value in np.quantile(values, [tail, 1.0 - tail])]


def classification_metrics(
    labels: list[int], scores: list[float], threshold: float, config: dict[str, Any]
) -> dict[str, Any]:
    settings = config["evaluation"]
    predictions = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    )
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "roc_auc_interval": bootstrap_auc_interval(
            labels,
            scores,
            settings["bootstrap_samples"],
            settings["confidence_level"],
            config["project"]["seed"],
        ),
        "confidence_level": settings["confidence_level"],
        "sensitivity": sensitivity,
        "specificity": specificity,
        "meets_who_minimum": sensitivity >= settings["target_sensitivity"]
        and specificity >= settings["target_specificity"],
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _specificity_by_group(
    paths: list[str], scores: list[float], threshold: float
) -> dict[str, float]:
    result = {}
    for group in ("health", "sick"):
        group_scores = [
            score
            for path, score in zip(paths, scores)
            if Path(path).parent.name.lower() == group
        ]
        result[group] = float(np.mean(np.asarray(group_scores) < threshold))
    return result


def _save_roc_plot(
    labels: list[int],
    scores: list[float],
    metrics: dict[str, Any],
    config: dict[str, Any],
    output_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(labels, scores)
    low, high = metrics["roc_auc_interval"]
    settings = config["evaluation"]
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot(
        fpr, tpr, label=f"Model, AUC = {metrics['roc_auc']:.3f} ({low:.3f} to {high:.3f})"
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    axis.scatter(
        [1 - metrics["specificity"]],
        [metrics["sensitivity"]],
        color="black",
        zorder=3,
        label="Chosen threshold",
    )
    axis.scatter(
        [1 - settings["target_specificity"]],
        [settings["target_sensitivity"]],
        marker="*",
        s=140,
        color="red",
        zorder=3,
        label="WHO minimum",
    )
    axis.set_xlabel("False positive rate (1 - specificity)")
    axis.set_ylabel("Sensitivity")
    axis.set_title("ROC curve on the final test split")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_confusion_plot(confusion: dict[str, int], output_path: Path) -> None:
    matrix = np.array(
        [[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]]
    )
    row_share = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(5, 4.5))
    axis.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{matrix[row, column]}\n{row_share[row, column]:.1%}",
                ha="center",
                va="center",
                color="white" if row_share[row, column] > 0.5 else "black",
            )
    axis.set_xticks([0, 1], ["non-TB", "TB"])
    axis.set_yticks([0, 1], ["non-TB", "TB"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion matrix on the final test split")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _save_missed_gallery(
    missed: list[tuple[str, float]], limit: int, output_path: Path
) -> None:
    shown = missed[:limit]
    columns = min(4, len(shown))
    rows = -(-len(shown) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4 * columns, 4.3 * rows), squeeze=False
    )
    for axis in axes.flat:
        axis.axis("off")
    for axis, (path, score) in zip(axes.flat, shown):
        with Image.open(path) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(f"{Path(path).name}, p(TB) = {score:.3f}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def evaluate_final_test(
    test_records: list[ImageRecord], config: dict[str, Any]
) -> dict[str, Any]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    lock_path = metrics_dir / "final_test_lock.json"
    predictions_path = metrics_dir / "final_test_predictions.csv"
    test_records = drop_duplicates(test_records, config)
    threshold = tuning_threshold(config)
    lock = {
        "model_sha256": selected_model_hash(config),
        "threshold": threshold,
    }
    if lock_path.is_file():
        if json.loads(lock_path.read_text(encoding="utf-8")) != lock:
            raise RuntimeError(
                "The final test was already started with another model or threshold. "
                "Evaluating a second choice on it would bias the result."
            )
    else:
        save_json(lock, lock_path)

    if predictions_path.is_file():
        print("Using the saved final test predictions.")
    else:
        device = choose_device()
        model, _ = load_selected_model(config, device)
        _, new_scores = predict(model, make_loader(test_records, config), device)
        temporary = predictions_path.with_suffix(".tmp")
        save_predictions(test_records, new_scores, temporary)
        temporary.replace(predictions_path)
    paths, labels, scores = load_predictions(predictions_path)

    metrics = classification_metrics(labels, scores, threshold, config)
    metrics["specificity_by_group"] = _specificity_by_group(paths, scores, threshold)
    save_json(metrics, metrics_dir / "final_test_metrics.json")
    _save_roc_plot(labels, scores, metrics, config, figures_dir / "roc_curve.png")
    _save_confusion_plot(metrics["confusion"], figures_dir / "confusion_matrix.png")
    missed = sorted(
        (
            (path, score)
            for path, label, score in zip(paths, labels, scores)
            if label == 1 and score < threshold
        ),
        key=lambda item: item[1],
    )
    if missed:
        _save_missed_gallery(
            missed,
            config["evaluation"]["missed_case_gallery_limit"],
            figures_dir / "missed_tb_gallery.png",
        )
    print(f"Missed TB cases: {len(missed)}")
    return metrics
