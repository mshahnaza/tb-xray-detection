import json
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image
from ultralytics import YOLO

from src.dataset import ImageRecord
from src.gradcam import point_in_boxes
from src.train import save_json


def _yolo_label(image_path: Path, boxes: list[dict[str, Any]]) -> str:
    with Image.open(image_path) as image:
        width, height = image.size
    lines = []
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        lines.append(
            f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
        )
    return "\n".join(lines)


def prepare_yolo_dataset(
    splits: dict[str, list[ImageRecord]],
    annotations: dict[str, list[dict[str, Any]]],
    work_dir: Path,
) -> Path:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for split, records in splits.items():
        image_dir = work_dir / "images" / split
        label_dir = work_dir / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for record in records:
            image_path = Path(record.image_path)
            boxes = annotations.get(image_path.name.lower(), [])
            if record.label == 1 and not boxes:
                continue
            shutil.copyfile(image_path, image_dir / image_path.name)
            (label_dir / f"{image_path.stem}.txt").write_text(
                _yolo_label(image_path, boxes), encoding="utf-8"
            )
    data_yaml = work_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": work_dir.resolve().as_posix(),
                **{split: f"images/{split}" for split in splits},
                "names": {0: "tb_lesion"},
            }
        ),
        encoding="utf-8",
    )
    return data_yaml


def _training_finished(last_path: Path) -> bool:
    # Ultralytics sets epoch to -1 in last.pt when training has finished.
    return torch.load(last_path, map_location="cpu", weights_only=False)["epoch"] == -1


def _top_box_hit_rate(
    model: YOLO,
    test_records: list[ImageRecord],
    annotations: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> float:
    hits = []
    for record in test_records:
        name = Path(record.image_path).name.lower()
        if record.label == 0 or name not in annotations:
            continue
        found = model.predict(
            record.image_path,
            imgsz=config["yolo"]["image_size"],
            conf=config["yolo"]["confidence_threshold"],
            verbose=False,
        )[0].boxes
        if len(found) == 0:
            hits.append(False)
            continue
        x, y = found.xywh[found.conf.argmax()][:2].tolist()
        hits.append(point_in_boxes(x, y, [box["xyxy"] for box in annotations[name]]))
    return sum(hits) / len(hits)


def run_yolo(
    splits: dict[str, list[ImageRecord]],
    annotations: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> dict[str, Any]:
    metrics_path = Path(config["paths"]["metrics_dir"]) / "yolo_metrics.json"
    if metrics_path.is_file():
        print("Using the saved YOLO metrics.")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    settings = config["yolo"]
    data_yaml = prepare_yolo_dataset(
        splits, annotations, Path(config["paths"]["extraction_dir"]) / "yolo_work"
    )
    yolo_dir = Path(config["paths"]["yolo_dir"]).resolve()
    weights_dir = yolo_dir / "tbx11k" / "weights"
    last_path = weights_dir / "last.pt"
    if not last_path.is_file():
        YOLO(settings["weights"]).train(
            data=str(data_yaml),
            epochs=settings["epochs"],
            imgsz=settings["image_size"],
            batch=settings["batch_size"],
            workers=config["training"]["num_workers"],
            project=str(yolo_dir),
            name="tbx11k",
            exist_ok=True,
            seed=config["project"]["seed"],
            fliplr=0.0,
        )
    elif not _training_finished(last_path):
        YOLO(str(last_path)).train(resume=True)

    model = YOLO(str(weights_dir / "best.pt"))
    validation = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=settings["image_size"],
        workers=config["training"]["num_workers"],
        project=str(yolo_dir),
        name="final_test",
        exist_ok=True,
    )
    metrics = {
        "final_test_map50": float(validation.box.map50),
        "top_box_hit_rate": _top_box_hit_rate(
            model, splits["test"], annotations, config
        ),
    }
    save_json(metrics, metrics_path)
    return metrics
