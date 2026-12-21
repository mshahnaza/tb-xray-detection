import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from scipy.stats import binomtest
from sklearn.metrics import roc_curve

from src.dataset import source_and_label, split_external
from src.duplicates import drop_duplicates
from src.evaluate import classification_metrics, selected_model_hash, tuning_threshold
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
    models: dict[str, dict[str, tuple[list[int], list[float]]]],
    results: dict[str, Any],
    config: dict[str, Any],
    output_path: Path,
) -> None:
    settings = config["evaluation"]
    figure, axes = plt.subplots(1, len(SOURCES), figsize=(5 * len(SOURCES), 5))
    for axis, source in zip(axes, SOURCES):
        for model_name, groups in models.items():
            false_positive_rate, sensitivity, _ = roc_curve(*groups[source])
            metrics = results[source][model_name]
            line = axis.plot(
                false_positive_rate,
                sensitivity,
                label=f"{model_name} model, AUC = {metrics['roc_auc']:.3f}",
            )[0]
            axis.scatter(
                [1 - metrics["specificity"]],
                [metrics["sensitivity"]],
                color=line.get_color(),
                zorder=3,
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.scatter(
            [1 - settings["target_specificity"]],
            [settings["target_sensitivity"]],
            marker="*",
            s=140,
            color="red",
            zorder=3,
            label="WHO minimum",
        )
        axis.set_title(source)
        axis.set_xlabel("False positive rate (1 - specificity)")
        axis.set_ylabel("Sensitivity")
        axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def evaluate_external(dataset_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    # The hash keeps predictions of an earlier choice from being used for this model.
    predictions_path = (
        metrics_dir / f"external_predictions_{selected_model_hash(config)[:8]}.csv"
    )
    threshold = tuning_threshold(config)
    records = drop_duplicates(split_external(dataset_root, config)[2], config)
    if predictions_path.is_file():
        print("Using the saved external predictions.")
    else:
        device = choose_device()
        model, _ = load_selected_model(config, device)
        _, new_scores = predict(model, make_loader(records, config), device)
        temporary = predictions_path.with_suffix(".tmp")
        save_predictions(records, new_scores, temporary)
        temporary.replace(predictions_path)

    test_images = {Path(record.image_path).parts[-3:] for record in records}
    first_model_dir = Path(config["paths"]["first_model_metrics_dir"])
    prediction_files = {
        "first": first_model_dir / "external_predictions.csv",
        "new": predictions_path,
    }
    models: dict[str, dict[str, tuple[list[int], list[float]]]] = {}
    for model_name, path in prediction_files.items():
        groups: dict[str, tuple[list[int], list[float]]] = {
            source: ([], []) for source in SOURCES
        }
        for image_path, label, score in zip(*load_predictions(path)):
            if Path(image_path).parts[-3:] in test_images:
                labels, scores = groups[source_and_label(image_path)[0]]
                labels.append(label)
                scores.append(score)
        models[model_name] = groups
    first_metrics = json.loads(
        (first_model_dir / "final_test_metrics.json").read_text(encoding="utf-8")
    )
    thresholds = {"first": first_metrics["threshold"], "new": threshold}
    results = {
        source: {
            model_name: _group_metrics(*groups[source], thresholds[model_name], config)
            for model_name, groups in models.items()
        }
        for source in SOURCES
    }
    save_json(results, metrics_dir / "external_metrics.json")
    _save_roc_plot(
        models,
        results,
        config,
        Path(config["paths"]["figures_dir"]) / "external_roc_curve.png",
    )
    return results
