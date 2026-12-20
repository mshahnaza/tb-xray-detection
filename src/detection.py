import json
import shutil
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from src.dataset import ImageRecord


def _write_yolo_label(
    output_path: Path,
    image_path: Path,
    boxes: list[dict[str, Any]],
) -> None:
    with Image.open(image_path) as image:
        width, height = image.size
        lines = []
        for box in boxes:
            x1, y1, x2, y2 = box["xyxy"]
            center_x = ((x1 + x2) / 2.0) / width
            center_y = ((y1 + y2) / 2.0) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"Invalid annotation box for {image_path}")
            lines.append(
                f"0 {center_x:.8f} {center_y:.8f} "
                f"{box_width:.8f} {box_height:.8f}"
            )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_yolo_dataset(
    training_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    annotations: dict[str, list[dict[str, Any]]],
    work_dir: str | Path,
) -> Path:
    root = Path(work_dir)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    split_records = {"train": training_records, "val": tuning_records}
    for split, records in split_records.items():
        for record in records:
            image_path = Path(record.image_path)
            boxes = annotations.get(image_path.name.lower(), [])
            if record.label == 1 and not boxes:
                continue
            image_destination = root / "images" / split / image_path.name
            label_destination = root / "labels" / split / f"{image_path.stem}.txt"
            if image_destination.exists() or image_destination.is_symlink():
                image_destination.unlink()
            try:
                image_destination.symlink_to(image_path)
            except OSError:
                shutil.copy2(image_path, image_destination)
            _write_yolo_label(label_destination, image_path, boxes)
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "tb_lesion"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return data_yaml


def train_yolo(
    training_records: list[ImageRecord],
    tuning_records: list[ImageRecord],
    annotations: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    if not config["yolo"]["enabled"]:
        raise RuntimeError("YOLO is disabled in configs/config.yaml.")
    from ultralytics import YOLO

    work_dir = Path(config["paths"]["extraction_dir"]) / "yolo_work"
    data_yaml = prepare_yolo_dataset(
        training_records, tuning_records, annotations, work_dir
    )
    output_dir = Path(config["paths"]["yolo_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / "tbx11k"
    last_path = run_dir / "weights" / "last.pt"
    if last_path.is_file():
        model = YOLO(str(last_path))
        model.train(resume=True)
    else:
        model = YOLO("yolov8n.pt")
        model.train(
            data=str(data_yaml),
            epochs=config["yolo"]["epochs"],
            imgsz=config["yolo"]["image_size"],
            batch=config["yolo"]["batch_size"],
            project=str(output_dir),
            name="tbx11k",
            exist_ok=True,
            seed=config["project"]["seed"],
            device=0 if torch_cuda_available() else "cpu",
        )
    best_path = run_dir / "weights" / "best.pt"
    validation = YOLO(str(best_path)).val(
        data=str(data_yaml),
        split="val",
        imgsz=config["yolo"]["image_size"],
        device=0 if torch_cuda_available() else "cpu",
    )
    result = {
        "best_checkpoint": str(best_path),
        "tuning_map50": float(validation.box.map50),
        "training_images": len(list((work_dir / "images" / "train").glob("*"))),
        "tuning_images": len(list((work_dir / "images" / "val").glob("*"))),
        "validation_split": "tuning",
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def torch_cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()
