import csv
import json
import os
import random
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.dataset import (
    ImageRecord,
    TBXrayDataset,
    create_train_tuning_split,
    make_public_records,
    records_to_dicts,
    source_and_label,
    split_external,
)
from src.model import AverageModel, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _class_counts(records: list[ImageRecord]) -> np.ndarray:
    return np.bincount([record.label for record in records], minlength=2)


def make_loader(
    records: list[ImageRecord],
    config: dict[str, Any],
    training: bool = False,
    balance_method: str | None = None,
) -> DataLoader:
    dataset = TBXrayDataset(
        records,
        image_size=config["models"]["image_size"],
        mean=config["models"]["imagenet_mean"],
        std=config["models"]["imagenet_std"],
        augment=training,
    )
    sampler = None
    if balance_method == "weighted_sampler":
        class_weights = 1.0 / _class_counts(records)
        sampler = WeightedRandomSampler(
            [float(class_weights[record.label]) for record in records],
            num_samples=len(records),
            replacement=True,
        )
    return DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=config["training"]["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def predict(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    scores: list[float] = []
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, _ in loader:
            probabilities = model(images.to(device)).softmax(dim=1)[:, 1]
            labels.extend(batch_labels.tolist())
            scores.extend(probabilities.cpu().tolist())
    return labels, scores


def save_predictions(
    records: list[ImageRecord], scores: list[float], path: Path
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "label", "probability"])
        for record, score in zip(records, scores):
            writer.writerow([record.image_path, record.label, score])


def load_predictions(path: Path) -> tuple[list[str], list[int], list[float]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return (
        [row["image_path"] for row in rows],
        [int(row["label"]) for row in rows],
        [float(row["probability"]) for row in rows],
    )


def load_selected_model(
    config: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, list[torch.nn.Module]]:
    checkpoint = torch.load(
        Path(config["paths"]["checkpoints_dir"]) / "best_model.pt",
        map_location=device,
        weights_only=True,
    )
    members, target_layers = [], []
    for saved in checkpoint["members"]:
        member, target_layer = build_model(saved["model_name"], pretrained=False)
        member.load_state_dict(saved["model_state"])
        members.append(member)
        target_layers.append(target_layer)
    return AverageModel(members).to(device).eval(), target_layers


def auc_by_source(
    records: list[ImageRecord], scores: list[float] | np.ndarray
) -> dict[str, float]:
    sources = np.array([source_and_label(record.image_path)[0] for record in records])
    labels = np.array([record.label for record in records])
    values = np.asarray(scores)
    return {
        str(source): float(roc_auc_score(labels[sources == source], values[sources == source]))
        for source in np.unique(sources)
    }


def _run_settings(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "image_size": config["models"]["image_size"],
        "batch_size": config["training"]["batch_size"],
        "learning_rate": config["training"]["learning_rate"],
        "weight_decay": config["training"]["weight_decay"],
        "tuning_fraction": config["splits"]["tuning_fraction"],
        "extra_sources": config["extra_sources"],
        "seed": config["project"]["seed"],
    }


def _run_experiment(
    model_name: str,
    balance_method: str,
    train_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    config: dict[str, Any],
) -> dict[str, Any]:
    seed = config["project"]["seed"]
    set_seed(seed)
    device = choose_device()
    run_dir = Path(config["paths"]["checkpoints_dir"]) / model_name / balance_method
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    settings = _run_settings(config)

    resuming = last_path.is_file()
    model, _ = build_model(
        model_name, pretrained=config["models"]["pretrained"] and not resuming
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    loss_weights = None
    if balance_method == "weighted_loss":
        counts = _class_counts(train_records)
        loss_weights = torch.tensor(
            len(train_records) / (2.0 * counts), dtype=torch.float32, device=device
        )
    criterion = torch.nn.CrossEntropyLoss(weight=loss_weights)
    train_loader = make_loader(
        train_records, config, training=True, balance_method=balance_method
    )
    tuning_loader = make_loader(tuning_records, config)

    start_epoch = 0
    best_auc = -1.0
    history: list[dict[str, float]] = []
    if resuming:
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise RuntimeError(
                f"{run_dir} was trained with other settings: {state['settings']}. "
                "Delete this folder on Drive to train again with the new ones."
            )
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = state["epoch"] + 1
        best_auc = state["best_auc"]
        history = state["history"]
        print(f"{model_name} / {balance_method}: {start_epoch} epochs already done")

    epochs = config["training"]["epochs"]
    for epoch in range(start_epoch, epochs):
        # A seed per epoch gives a resumed run the same image order as an unbroken one.
        set_seed(seed + epoch)
        model.train()
        loss_sum = 0.0
        for images, labels, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
        _, tuning_scores = predict(model, tuning_loader, device)
        source_auc = auc_by_source(tuning_records, tuning_scores)
        tuning_auc = float(np.mean(list(source_auc.values())))
        train_loss = loss_sum / len(train_records)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "tuning_auc": tuning_auc,
                "auc_by_source": source_auc,
            }
        )
        if tuning_auc > best_auc:
            best_auc = tuning_auc
            save_checkpoint(
                {
                    "model_state": model.state_dict(),
                    "model_name": model_name,
                    "balance_method": balance_method,
                    "epoch": epoch,
                    "tuning_auc": tuning_auc,
                },
                best_path,
            )
        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_auc": best_auc,
                "history": history,
                "settings": settings,
            },
            last_path,
        )
        print(
            f"{model_name} / {balance_method} / epoch {epoch + 1}/{epochs}: "
            f"loss={train_loss:.4f}, tuning_auc={tuning_auc:.4f} "
            + str({source: round(auc, 3) for source, auc in source_auc.items()}),
            flush=True,
        )

    best_state = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state"])
    _, tuning_scores = predict(model, tuning_loader, device)
    predictions_path = run_dir / "tuning_predictions.csv"
    save_predictions(tuning_records, tuning_scores, predictions_path)
    return {
        "model_name": model_name,
        "balance_method": balance_method,
        "tuning_auc": best_state["tuning_auc"],
        "best_epoch": best_state["epoch"] + 1,
        "checkpoint_path": str(best_path),
        "tuning_predictions_path": str(predictions_path),
        "history": history,
    }


def _compare_combinations(
    runs: list[dict[str, Any]], tuning_records: list[ImageRecord]
) -> list[dict[str, Any]]:
    scores = [load_predictions(Path(run["tuning_predictions_path"]))[2] for run in runs]
    results = []
    for size in range(1, len(runs) + 1):
        for chosen in combinations(range(len(runs)), size):
            average = np.mean([scores[index] for index in chosen], axis=0)
            source_auc = auc_by_source(tuning_records, average)
            results.append(
                {
                    "models": " + ".join(runs[index]["model_name"] for index in chosen),
                    "tuning_auc": float(np.mean(list(source_auc.values()))),
                    "auc_by_source": source_auc,
                    "run_indices": list(chosen),
                }
            )
    return results


def prepare_splits(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[
    list[ImageRecord],
    list[ImageRecord],
    list[ImageRecord],
    dict[str, list[dict[str, Any]]],
    list[dict[str, str]],
]:
    official_train, test_records, annotations, excluded = make_public_records(
        dataset_root, config
    )
    train_records, tuning_records = create_train_tuning_split(
        official_train, config["splits"]["tuning_fraction"], config["project"]["seed"]
    )
    return train_records, tuning_records, test_records, annotations, excluded


def train_all(dataset_root: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    metrics_dir = Path(config["paths"]["metrics_dir"])
    if (metrics_dir / "final_test_lock.json").is_file():
        raise RuntimeError(
            "The final test (notebook 03) has already started. Training again now "
            "would mean choosing a model after seeing the test split."
        )
    train_records, tuning_records, test_records, _, excluded = prepare_splits(
        dataset_root, config
    )
    extra_train, extra_tuning, extra_test = split_external(dataset_root, config)
    train_records += extra_train * config["extra_sources"]["repeat_per_epoch"]
    tuning_records += extra_tuning
    save_json(
        {
            "training": records_to_dicts(train_records),
            "tuning": records_to_dicts(tuning_records),
            "final_test": records_to_dicts(test_records),
            "external_test": records_to_dicts(extra_test),
            "excluded": excluded,
        },
        metrics_dir / "split_manifest.json",
    )
    print(
        f"Images: {len(train_records)} training, {len(tuning_records)} tuning, "
        f"{len(test_records)} final test, {len(excluded)} excluded\n"
        f"From other sources: {len(extra_train)} training images, each used "
        f"{config['extra_sources']['repeat_per_epoch']} times per epoch, "
        f"{len(extra_tuning)} tuning, {len(extra_test)} external test"
    )
    runs = [
        _run_experiment(model_name, balance_method, train_records, tuning_records, config)
        for model_name in config["models"]["names"]
        for balance_method in config["training"]["balance_methods"]
    ]
    candidates = _compare_combinations(runs, tuning_records)
    selected = max(candidates, key=lambda candidate: candidate["tuning_auc"])
    selected_runs = [runs[index] for index in selected["run_indices"]]
    members = []
    for run in selected_runs:
        state = torch.load(run["checkpoint_path"], map_location="cpu", weights_only=True)
        members.append({key: state[key] for key in ("model_name", "model_state")})
    save_checkpoint(
        {"members": members},
        Path(config["paths"]["checkpoints_dir"]) / "best_model.pt",
    )
    save_predictions(
        tuning_records,
        np.mean(
            [load_predictions(Path(run["tuning_predictions_path"]))[2] for run in selected_runs],
            axis=0,
        ).tolist(),
        metrics_dir / "selected_tuning_predictions.csv",
    )
    summary = {"runs": runs, "candidates": candidates, "selected": selected}
    save_json(summary, metrics_dir / "training_summary.json")
    return summary
