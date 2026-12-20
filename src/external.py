from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_curve

from src.dataset import IMAGE_SUFFIXES, ImageRecord
from src.evaluate import classification_metrics, tuning_threshold
from src.train import (
    choose_device,
    load_predictions,
    load_selected_model,
    make_loader,
    predict,
    save_json,
    save_predictions,
)

SOURCES = ("Montgomery", "Shenzhen", "DA+DB")


def source_and_label(path: str | Path) -> tuple[str, int]:
    # Same rules as mmdet/datasets/pipelines/loading.py in the official TBX11K code.
    path = Path(path)
    if path.name.startswith("MCUCXR"):
        return "Montgomery", int(path.stem[-1] == "1")
    if path.name.startswith("CHNCXR"):
        return "Shenzhen", int(path.stem[-1] == "1")
    if "da+db" in path.parts:
        return "DA+DB", int(path.name.startswith("p"))
    raise ValueError(f"Unknown external image: {path}")


def external_records(dataset_root: Path) -> list[ImageRecord]:
    return [
        ImageRecord(str(path), source_and_label(path)[1], "external")
        for path in sorted((dataset_root / "imgs" / "extra").rglob("*"))
        if path.suffix.lower() in IMAGE_SUFFIXES
    ]


def youden_threshold(labels: list[int], scores: list[float]) -> float:
    false_positive_rate, sensitivity, thresholds = roc_curve(labels, scores)
    return float(thresholds[np.argmax(sensitivity - false_positive_rate)])


def external_thresholds(config: dict[str, Any]) -> dict[str, float]:
    _, labels, scores = load_predictions(
        Path(config["paths"]["metrics_dir"]) / "selected_tuning_predictions.csv"
    )
    return {
        "original": tuning_threshold(config),
        "youden": youden_threshold(labels, scores),
    }


def _group_metrics(
    labels: list[int], scores: list[float], threshold: float, config: dict[str, Any]
) -> dict[str, Any]:
    metrics = classification_metrics(labels, scores, threshold, config)
    counts = metrics["confusion"]
    for name, correct, wrong in (("sensitivity", "tp", "fn"), ("specificity", "tn", "fp")):
        total = counts[correct] + counts[wrong]
        interval = binomtest(counts[correct], total).proportion_ci(
            config["evaluation"]["confidence_level"], method="wilson"
        )
        metrics[f"{name}_interval"] = [float(interval.low), float(interval.high)]
    return metrics


def _save_roc_plot(
    groups: dict[str, tuple[list[int], list[float]]],
    results: dict[str, Any],
    config: dict[str, Any],
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(7, 6))
    for name, (labels, scores) in groups.items():
        false_positive_rate, sensitivity, _ = roc_curve(labels, scores)
        auc = results[name]["original"]["roc_auc"]
        axis.plot(
            false_positive_rate,
            sensitivity,
            color="black" if name == "All" else None,
            label=f"{name}, AUC = {auc:.3f}",
        )
    for rule, marker in (("original", "o"), ("youden", "s")):
        point = results["All"][rule]
        axis.scatter(
            [1 - point["specificity"]],
            [point["sensitivity"]],
            marker=marker,
            color="black",
            zorder=3,
            label=f"All, {rule} threshold",
        )
    settings = config["evaluation"]
    axis.scatter(
        [1 - settings["target_specificity"]],
        [settings["target_sensitivity"]],
        marker="*",
        s=140,
        color="red",
        zorder=3,
        label="WHO minimum",
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set_xlabel("False positive rate (1 - specificity)")
    axis.set_ylabel("Sensitivity")
    axis.set_title("ROC curves on images from other sources")
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def evaluate_external(dataset_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    predictions_path = metrics_dir / "external_predictions.csv"
    thresholds = external_thresholds(config)
    if predictions_path.is_file():
        print("Using the saved external predictions.")
    else:
        records = external_records(dataset_root)
        device = choose_device()
        model, _ = load_selected_model(config, device)
        _, new_scores = predict(model, make_loader(records, config), device)
        temporary = predictions_path.with_suffix(".tmp")
        save_predictions(records, new_scores, temporary)
        temporary.replace(predictions_path)
    paths, labels, scores = load_predictions(predictions_path)

    groups = {"All": (labels, scores)}
    for source in SOURCES:
        chosen = [
            index
            for index, path in enumerate(paths)
            if source_and_label(path)[0] == source
        ]
        groups[source] = (
            [labels[index] for index in chosen],
            [scores[index] for index in chosen],
        )
    results = {
        name: {
            rule: _group_metrics(group_labels, group_scores, threshold, config)
            for rule, threshold in thresholds.items()
        }
        for name, (group_labels, group_scores) in groups.items()
    }
    save_json(results, metrics_dir / "external_metrics.json")
    _save_roc_plot(
        groups,
        results,
        config,
        Path(config["paths"]["figures_dir"]) / "external_roc_curve.png",
    )
    return results
