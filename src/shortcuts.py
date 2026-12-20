import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.dataset import ImageRecord, TBXrayDataset
from src.gradcam import image_transform
from src.model import build_model
from src.train import choose_device, load_selected_model, predict, save_json, set_seed

PROPERTIES = ("brightness", "contrast", "sharpness", "black_share", "file_kb")


def cover_boxes(pixels: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    covered = pixels.copy()
    for x1, y1, x2, y2 in boxes:
        covered[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))] = pixels.mean()
    return covered


def move_boxes(
    boxes: list[list[float]], image_size: tuple[int, int], rng: np.random.Generator
) -> list[list[float]] | None:
    width, height = image_size
    moved = []
    for x1, y1, x2, y2 in boxes:
        box_width, box_height = x2 - x1, y2 - y1
        for _ in range(500):
            x = rng.uniform(0, width - box_width)
            y = rng.uniform(0, height - box_height)
            if all(
                x + box_width <= a1 or x >= a2 or y + box_height <= b1 or y >= b2
                for a1, b1, a2, b2 in boxes
            ):
                moved.append([x, y, x + box_width, y + box_height])
                break
        else:
            return None
    return moved


def covered_lesion_test(
    tuning_records: list[ImageRecord],
    annotations: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    device = choose_device()
    model, _ = load_selected_model(config, device)
    transform = image_transform(config)
    rng = np.random.default_rng(config["project"]["seed"])

    def tb_score(pixels: np.ndarray) -> float:
        tensor = transform(Image.fromarray(pixels).convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            non_tb, tb = model(tensor.to(device))[0].tolist()
        return tb - non_tb

    rows = []
    skipped = 0
    for record in tuning_records:
        if record.label == 0:
            continue
        boxes = [box["xyxy"] for box in annotations[Path(record.image_path).name.lower()]]
        with Image.open(record.image_path) as image:
            pixels = np.asarray(image.convert("L"))
        other_place = move_boxes(boxes, (pixels.shape[1], pixels.shape[0]), rng)
        if other_place is None:
            skipped += 1
            continue
        rows.append(
            {
                "unchanged": tb_score(pixels),
                "lesion_covered": tb_score(cover_boxes(pixels, boxes)),
                "other_place_covered": tb_score(cover_boxes(pixels, other_place)),
            }
        )
    table = pd.DataFrame(rows)
    return {
        "tb_images": len(table),
        "skipped_no_free_place": skipped,
        "median_score": table.median().to_dict(),
        "share_called_tb_at_0.5": (table > 0).mean().to_dict(),
    }


def keep_frame(pixels: np.ndarray, frame_share: float) -> np.ndarray:
    height, width = pixels.shape
    top, left = round(height * frame_share), round(width * frame_share)
    framed = pixels.copy()
    framed[top : height - top, left : width - left] = 0
    return framed


def shrink(pixels: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(pixels).resize((size, size), Image.Resampling.BOX)
    )


class ViewDataset(Dataset):
    def __init__(
        self, records: list[ImageRecord], view: str, config: dict[str, Any]
    ) -> None:
        self.records = records
        self.view = view
        self.settings = config["shortcuts"]
        self.transform = TBXrayDataset(
            [],
            image_size=self.settings["image_size"],
            mean=config["models"]["imagenet_mean"],
            std=config["models"]["imagenet_std"],
        ).transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        record = self.records[index]
        with Image.open(record.image_path) as image:
            pixels = np.asarray(image.convert("L"))
        if self.view == "frame_only":
            pixels = keep_frame(pixels, self.settings["frame_share"])
        elif self.view == "tiny":
            pixels = shrink(pixels, self.settings["tiny_size"])
        tensor = self.transform(Image.fromarray(pixels).convert("RGB"))
        return tensor, record.label, record.image_path


def _train_on_view(
    view: str,
    train_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    config: dict[str, Any],
) -> dict[str, float]:
    set_seed(config["project"]["seed"])
    device = choose_device()
    model, _ = build_model("resnet18", pretrained=config["models"]["pretrained"])
    model.to(device)
    counts = np.bincount([record.label for record in train_records])
    weights = torch.tensor(
        len(train_records) / (2.0 * counts), dtype=torch.float32, device=device
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["training"]["learning_rate"]
    )
    train_loader, tuning_loader = (
        DataLoader(
            ViewDataset(records, view, config),
            batch_size=config["shortcuts"]["batch_size"],
            shuffle=shuffle,
            num_workers=config["training"]["num_workers"],
        )
        for records, shuffle in ((train_records, True), (tuning_records, False))
    )
    for epoch in range(config["shortcuts"]["epochs"]):
        model.train()
        for images, labels, _ in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        print(f"{view}: epoch {epoch + 1} done", flush=True)
    labels, scores = predict(model, tuning_loader, device)
    folders = np.array(
        [Path(record.image_path).parent.name.lower() for record in tuning_records]
    )
    result = {"tb_vs_all": float(roc_auc_score(labels, scores))}
    for group in ("health", "sick"):
        chosen = (folders == "tb") | (folders == group)
        result[f"tb_vs_{group}"] = float(
            roc_auc_score(np.asarray(labels)[chosen], np.asarray(scores)[chosen])
        )
    return result


def view_test(
    train_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    config: dict[str, Any],
) -> dict[str, dict[str, float]]:
    path = Path(config["paths"]["metrics_dir"]) / "shortcut_views.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for view in ("full", "frame_only", "tiny"):
        if view not in results:
            results[view] = _train_on_view(view, train_records, tuning_records, config)
            save_json(results, path)
    return results


def save_view_examples(
    records: list[ImageRecord], config: dict[str, Any], output_path: Path
) -> None:
    settings = config["shortcuts"]
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    with Image.open(records[0].image_path) as image:
        pixels = np.asarray(image.convert("L"))
    views = {
        "full": pixels,
        "frame_only": keep_frame(pixels, settings["frame_share"]),
        "tiny": shrink(pixels, settings["tiny_size"]),
    }
    for axis, (name, view) in zip(axes, views.items()):
        axis.imshow(view, cmap="gray", vmin=0, vmax=255)
        axis.set_title(name)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def image_properties(record: ImageRecord, group: str) -> dict[str, Any]:
    with Image.open(record.image_path) as image:
        mode, size = image.mode, f"{image.width}x{image.height}"
        pixels = np.asarray(image.convert("L"), dtype=np.float32)
    neighbours = (
        pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:]
    )
    return {
        "group": group,
        "split": record.split,
        "label": record.label,
        "mode": mode,
        "size": size,
        "brightness": float(pixels.mean()),
        "contrast": float(pixels.std()),
        "sharpness": float((neighbours - 4 * pixels[1:-1, 1:-1]).std()),
        "black_share": float((pixels < 10).mean()),
        "file_kb": Path(record.image_path).stat().st_size / 1024,
    }


def property_test(
    train_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    other_records: list[ImageRecord],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, float]]:
    parts = []
    for part, records in (
        ("train", train_records),
        ("tuning", tuning_records),
        ("external", other_records),
    ):
        rows = [
            image_properties(
                record,
                "external" if part == "external" else Path(record.image_path).parent.name,
            )
            for record in records
        ]
        parts.append(pd.DataFrame(rows).assign(split=part))
    table = pd.concat(parts, ignore_index=True)
    train = table[table["split"] == "train"]
    tuning = table[table["split"] == "tuning"]
    results = {}
    for columns in [[name] for name in PROPERTIES] + [list(PROPERTIES)]:
        classifier = make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced")
        ).fit(train[columns], train["label"])
        scores = classifier.predict_proba(tuning[columns])[:, 1]
        name = columns[0] if len(columns) == 1 else "all_together"
        results[name] = float(roc_auc_score(tuning["label"], scores))

    figure, axes = plt.subplots(1, len(PROPERTIES), figsize=(3.4 * len(PROPERTIES), 4))
    groups = ["health", "sick", "tb", "external"]
    for axis, name in zip(axes, PROPERTIES):
        axis.boxplot(
            [table.loc[table["group"] == group, name] for group in groups],
            showfliers=False,
        )
        axis.set_xticks(range(1, len(groups) + 1), groups)
        axis.set_title(name)
    figure.tight_layout()
    figure.savefig(
        Path(config["paths"]["figures_dir"]) / "image_properties.png", dpi=130
    )
    plt.close(figure)
    return table, results
