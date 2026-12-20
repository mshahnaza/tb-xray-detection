import csv
import json
import os
import random
import shutil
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
    discover_split_files,
    make_public_records,
    read_split_list,
    records_to_dicts,
)
from src.model import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(setting: str) -> torch.device:
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(setting)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _class_weights(records: list[ImageRecord], device: torch.device) -> torch.Tensor:
    counts = np.bincount([record.label for record in records], minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes must be present in the training split.")
    weights = len(records) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _make_loader(
    records: list[ImageRecord],
    config: dict[str, Any],
    augment: bool,
    shuffle: bool,
    balance_method: str | None = None,
) -> DataLoader:
    model_config = config["models"]
    training = config["training"]
    dataset = TBXrayDataset(
        records,
        image_size=model_config["image_size"],
        mean=model_config["imagenet_mean"],
        std=model_config["imagenet_std"],
        augment=augment,
    )
    sampler = None
    if balance_method == "weighted_sampler":
        counts = np.bincount([record.label for record in records], minlength=2)
        if np.any(counts == 0):
            raise ValueError("Both classes must be present in the training split.")
        sample_weights = [1.0 / counts[record.label] for record in records]
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(records),
            replacement=True,
        )
    return DataLoader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=training["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )


def _predict(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[int], list[float], list[str]]:
    labels: list[int] = []
    scores: list[float] = []
    paths: list[str] = []
    model.eval()
    with torch.inference_mode():
        for images, batch_labels, batch_paths in loader:
            probabilities = model(images.to(device)).softmax(dim=1)[:, 1]
            labels.extend(batch_labels.tolist())
            scores.extend(probabilities.cpu().tolist())
            paths.extend(batch_paths)
    return labels, scores, paths


def _save_prediction_rows(
    records: list[ImageRecord], labels: list[int], scores: list[float], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "label", "probability"])
        writer.writerows(
            (record.image_path, label, score)
            for record, label, score in zip(records, labels, scores)
        )


def _run_experiment(
    model_name: str,
    balance_method: str,
    train_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    set_seed(seed)
    device = choose_device(config["training"]["device"])
    run_dir = (
        Path(config["paths"]["checkpoints_dir"])
        / model_name
        / balance_method
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    model, _ = build_model(
        model_name,
        pretrained=config["models"]["pretrained"] and not last_path.is_file(),
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=_class_weights(train_records, device)
        if balance_method == "weighted_loss"
        else None
    )
    train_loader = _make_loader(
        train_records,
        config,
        augment=True,
        shuffle=True,
        balance_method=balance_method,
    )
    tuning_loader = _make_loader(
        tuning_records, config, augment=False, shuffle=False
    )
    best_auc = -1.0
    start_epoch = 0
    if config["training"]["resume"] and last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = state["epoch"] + 1
        best_auc = state["best_auc"]
    epochs = config["training"]["epochs"]
    for epoch in range(start_epoch, epochs):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for images, labels, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            sample_count += labels.size(0)
        tuning_labels, tuning_scores, _ = _predict(model, tuning_loader, device)
        if len(set(tuning_labels)) != 2:
            raise ValueError("The tuning split must contain both classes.")
        tuning_auc = float(roc_auc_score(tuning_labels, tuning_scores))
        epoch_state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_auc": max(best_auc, tuning_auc),
            "model_name": model_name,
            "balance_method": balance_method,
        }
        _atomic_torch_save(epoch_state, last_path)
        if tuning_auc > best_auc:
            best_auc = tuning_auc
            _atomic_torch_save(
                {
                    "model_state": model.state_dict(),
                    "model_name": model_name,
                    "balance_method": balance_method,
                    "epoch": epoch,
                    "tuning_auc": tuning_auc,
                },
                best_path,
            )
        print(
            f"{model_name} / {balance_method} / epoch {epoch + 1}/{epochs}: "
            f"loss={loss_sum / sample_count:.4f}, tuning_auc={tuning_auc:.4f}"
        )
    if not best_path.is_file():
        raise RuntimeError(f"No best checkpoint was written for {run_dir}.")
    best_state = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state"])
    tuning_labels, tuning_scores, _ = _predict(model, tuning_loader, device)
    predictions_path = run_dir / "tuning_predictions.csv"
    _save_prediction_rows(
        tuning_records, tuning_labels, tuning_scores, predictions_path
    )
    summary = {
        "model_name": model_name,
        "balance_method": balance_method,
        "tuning_auc": float(best_state["tuning_auc"]),
        "best_epoch": int(best_state["epoch"]),
        "checkpoint_path": str(best_path),
        "tuning_predictions_path": str(predictions_path),
    }
    _atomic_json_save(summary, run_dir / "summary.json")
    return summary


def prepare_splits(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord], list[ImageRecord], dict[str, Any]]:
    train_all, test_records, annotations = make_public_records(dataset_root, config)
    training_records, tuning_records = create_train_tuning_split(
        train_all,
        config["splits"]["tuning_fraction"],
        config["project"]["seed"],
    )
    return training_records, tuning_records, test_records, train_all, annotations


def train_all(
    dataset_root: str | Path, config: dict[str, Any]
) -> dict[str, Any]:
    seed = config["project"]["seed"]
    set_seed(seed)
    train_records, tuning_records, test_records, train_all, annotations = (
        prepare_splits(dataset_root, config)
    )
    output_dir = Path(config["paths"]["outputs_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_split_files = discover_split_files(
        dataset_root,
        config["data"].get("train_list"),
        config["data"].get("val_list"),
    )
    raw_public_records = read_split_list(
        raw_split_files["train"], dataset_root, "train"
    ) + read_split_list(raw_split_files["val"], dataset_root, "val")
    dual_names = {
        name
        for name, entries in annotations.items()
        if {entry["category_id"] for entry in entries} == {1, 2}
    }
    excluded_dual_count = sum(
        Path(record.image_path).name.lower() in dual_names
        for record in raw_public_records
        if record.label == 1
    )
    manifest = {
        "training": records_to_dicts(train_records),
        "tuning": records_to_dicts(tuning_records),
        "official_train_after_exclusion": records_to_dicts(train_all),
        "official_val_after_exclusion": records_to_dicts(test_records),
    }
    _atomic_json_save(manifest, output_dir / "split_manifest.json")
    model_summaries = []
    for model_name in config["models"]["names"]:
        for balance_method in config["training"]["balance_methods"]:
            model_summaries.append(
                _run_experiment(
                    model_name,
                    balance_method,
                    train_records,
                    tuning_records,
                    config,
                    seed,
                )
            )
    selected = max(model_summaries, key=lambda row: row["tuning_auc"])
    selected_checkpoint = Path(selected["checkpoint_path"])
    best_model_path = Path(config["paths"]["checkpoints_dir"]) / "best_model.pt"
    shutil.copy2(selected_checkpoint, best_model_path)
    with Path(selected["tuning_predictions_path"]).open(
        newline="", encoding="utf-8"
    ) as file:
        selected_predictions = list(csv.DictReader(file))
    tuning_payload = {
        "model_name": selected["model_name"],
        "balance_method": selected["balance_method"],
        "tuning_auc": selected["tuning_auc"],
        "labels": [int(row["label"]) for row in selected_predictions],
        "probabilities": [
            float(row["probability"]) for row in selected_predictions
        ],
        "image_paths": [row["image_path"] for row in selected_predictions],
    }
    _atomic_json_save(
        tuning_payload, output_dir / "selected_tuning_predictions.json"
    )
    _atomic_json_save(
        {
            "model_name": selected["model_name"],
            "balance_method": selected["balance_method"],
            "tuning_auc": selected["tuning_auc"],
        },
        output_dir / "selected_model.json",
    )
    result = {
        "runs": model_summaries,
        "selected_model": selected,
        "best_model_path": str(best_model_path),
        "training_count": len(train_records),
        "tuning_count": len(tuning_records),
        "official_val_count": len(test_records),
        "excluded_dual_type_count": excluded_dual_count,
    }
    _atomic_json_save(result, output_dir / "training_summary.json")
    print(json.dumps(result, indent=2))
    return result
