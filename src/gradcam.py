import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
from PIL import Image

from src.dataset import ImageRecord, load_annotations
from src.model import build_model
from src.train import choose_device


def pointing_game_hit(
    heatmap: np.ndarray,
    boxes_xyxy: list[list[float]],
    image_size: tuple[int, int],
) -> bool:
    if not boxes_xyxy:
        raise ValueError("At least one ground-truth box is required.")
    width, height = image_size
    resized = np.asarray(
        Image.fromarray(heatmap.astype(np.float32)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    )
    y_peak, x_peak = np.unravel_index(np.argmax(resized), resized.shape)
    return any(
        x1 <= x_peak <= x2 and y1 <= y_peak <= y2
        for x1, y1, x2, y2 in boxes_xyxy
    )


def _image_tensor(image: Image.Image, config: dict[str, Any]) -> torch.Tensor:
    from torchvision import transforms

    pipeline = transforms.Compose(
        [
            transforms.Resize(
                (config["models"]["image_size"], config["models"]["image_size"])
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                config["models"]["imagenet_mean"], config["models"]["imagenet_std"]
            ),
        ]
    )
    return pipeline(image.convert("RGB")).unsqueeze(0)


def _save_overlay(
    image: Image.Image, heatmap: np.ndarray, output_path: Path
) -> None:
    width, height = image.size
    resized = np.asarray(
        Image.fromarray(heatmap.astype(np.float32)).resize(
            (width, height), Image.Resampling.BILINEAR
        )
    )
    original = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    colored = matplotlib.colormaps["jet"](resized)[..., :3]
    blended = np.clip(0.55 * original + 0.45 * colored, 0.0, 1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((blended * 255).astype(np.uint8)).save(output_path)


def run_gradcam(
    dataset_root: str | Path, records: list[ImageRecord], config: dict[str, Any]
) -> dict[str, Any]:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    output_dir = Path(config["paths"]["gradcam_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(
        (
            Path(config["paths"]["outputs_dir"]) / "selected_model.json"
        ).read_text(encoding="utf-8")
    )
    checkpoint_path = Path(config["paths"]["checkpoints_dir"]) / "best_model.pt"
    device = choose_device(config["training"]["device"])
    model, target_layer = build_model(selection["model_name"], pretrained=False)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    annotations = load_annotations(
        dataset_root, config["data"]["annotation_category_ids"]
    )
    candidates = [
        record
        for record in records
        if record.label == 1
        and annotations.get(Path(record.image_path).name.lower())
    ][: config["gradcam"]["max_images"]]
    if not candidates:
        raise ValueError("No annotated TB images are available for Grad-CAM.")
    output_rows = []
    hits = 0
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        for index, record in enumerate(candidates):
            image = Image.open(record.image_path).convert("RGB")
            tensor = _image_tensor(image, config).to(device)
            heatmap = cam(
                input_tensor=tensor,
                targets=[ClassifierOutputTarget(1)],
            )[0]
            image_boxes = [
                box["xyxy"]
                for box in annotations[Path(record.image_path).name.lower()]
            ]
            hit = pointing_game_hit(heatmap, image_boxes, image.size)
            hits += int(hit)
            overlay_path = output_dir / f"case_{index:04d}.png"
            _save_overlay(image, heatmap, overlay_path)
            output_rows.append(
                {
                    "image_path": record.image_path,
                    "heatmap_path": str(overlay_path),
                    "pointing_game_hit": hit,
                    "box_count": len(image_boxes),
                }
            )
    results = {
        "evaluated_images": len(output_rows),
        "pointing_game_hits": hits,
        "pointing_game_hit_rate": hits / len(output_rows),
        "warning": "A pointing-game hit is not proof of clinical explainability.",
    }
    with (output_dir / "pointing_game_cases.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)
    (output_dir / "pointing_game_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))
    return results
