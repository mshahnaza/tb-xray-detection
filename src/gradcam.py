import csv
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src.dataset import ImageRecord, TBXrayDataset
from src.evaluate import tuning_threshold
from src.train import choose_device, load_selected_model, save_json


def _resize_heatmap(heatmap: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(heatmap.astype(np.float32)).resize(
            image_size, Image.Resampling.BILINEAR
        )
    )


def point_in_boxes(x: float, y: float, boxes: list[list[float]]) -> bool:
    return any(x1 <= x <= x2 and y1 <= y <= y2 for x1, y1, x2, y2 in boxes)


def pointing_game_hit(
    heatmap: np.ndarray, boxes: list[list[float]], image_size: tuple[int, int]
) -> bool:
    resized = _resize_heatmap(heatmap, image_size)
    y, x = np.unravel_index(np.argmax(resized), resized.shape)
    return point_in_boxes(x, y, boxes)


def box_area_share(boxes: list[list[float]], image_size: tuple[int, int]) -> float:
    width, height = image_size
    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask[int(y1) : int(np.ceil(y2)), int(x1) : int(np.ceil(x2))] = True
    return float(mask.mean())


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray) -> np.ndarray:
    original = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    colored = matplotlib.colormaps["jet"](_resize_heatmap(heatmap, image.size))[..., :3]
    return ((0.55 * original + 0.45 * colored) * 255).astype(np.uint8)


def explain_image(
    cam: GradCAM, image: Image.Image, transform: Any, device: torch.device
) -> tuple[float, np.ndarray]:
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    heatmap = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(1)])[0]
    probability = float(cam.outputs.detach().softmax(dim=1)[0, 1])
    return probability, heatmap


def image_transform(config: dict[str, Any]) -> Any:
    return TBXrayDataset(
        [],
        image_size=config["models"]["image_size"],
        mean=config["models"]["imagenet_mean"],
        std=config["models"]["imagenet_std"],
    ).transform


def _save_examples(
    rows: list[dict[str, Any]],
    annotations: dict[str, list[dict[str, Any]]],
    title: str,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        2, len(rows), figsize=(3.6 * len(rows), 7.6), squeeze=False
    )
    for column, row in enumerate(rows):
        with Image.open(row["image_path"]) as image:
            axes[0, column].imshow(image.convert("L"), cmap="gray")
        with Image.open(row["heatmap_path"]) as overlay:
            axes[1, column].imshow(overlay.convert("RGB"))
        for axis in axes[:, column]:
            axis.axis("off")
            for box in annotations[Path(row["image_path"]).name.lower()]:
                x1, y1, x2, y2 = box["xyxy"]
                axis.add_patch(
                    Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", lw=2
                    )
                )
        axes[0, column].set_title(
            f"{Path(row['image_path']).name}\np(TB) = {row['probability']:.3f}"
        )
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=120)
    plt.close(figure)


def run_gradcam(
    test_records: list[ImageRecord],
    annotations: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    output_dir = Path(config["paths"]["gradcam_dir"])
    device = choose_device()
    model, target_layer = load_selected_model(config, device)
    transform = image_transform(config)
    threshold = tuning_threshold(config)
    rows = []
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for record in test_records:
            name = Path(record.image_path).name
            if record.label == 0 or name.lower() not in annotations:
                continue
            boxes = [box["xyxy"] for box in annotations[name.lower()]]
            with Image.open(record.image_path) as file:
                image = file.convert("RGB")
            probability, heatmap = explain_image(cam, image, transform, device)
            heatmap_path = output_dir / name
            Image.fromarray(overlay_heatmap(image, heatmap)).save(heatmap_path)
            rows.append(
                {
                    "image_path": record.image_path,
                    "heatmap_path": str(heatmap_path),
                    "probability": probability,
                    "detected_as_tb": probability >= threshold,
                    "hit": pointing_game_hit(heatmap, boxes, image.size),
                    "box_area_share": box_area_share(boxes, image.size),
                }
            )
    with (output_dir / "pointing_game_cases.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    detected = [row for row in rows if row["detected_as_tb"]]
    results = {
        "tb_images": len(rows),
        "hit_rate": float(np.mean([row["hit"] for row in rows])),
        "random_point_hit_rate": float(np.mean([row["box_area_share"] for row in rows])),
        "detected_tb_images": len(detected),
        "hit_rate_when_detected": float(np.mean([row["hit"] for row in detected]))
        if detected
        else None,
    }
    save_json(results, Path(config["paths"]["metrics_dir"]) / "pointing_game.json")

    by_probability = sorted(rows, key=lambda row: row["probability"], reverse=True)
    limit = config["gradcam"]["gallery_examples"]
    for hit, label in ((True, "good"), (False, "bad")):
        examples = [row for row in by_probability if row["hit"] == hit][:limit]
        if examples:
            place = "inside" if hit else "outside"
            _save_examples(
                examples,
                annotations,
                f"Heatmap peak {place} the radiologist boxes (green)",
                Path(config["paths"]["figures_dir"]) / f"gradcam_{label}_examples.png",
            )
    return results
