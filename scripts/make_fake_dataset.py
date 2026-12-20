import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    root = Path(__file__).resolve().parents[1] / ".test-data" / "tbx11k"
    if root.exists():
        raise RuntimeError(f"Refusing to overwrite existing fake dataset: {root}")
    np.random.seed(42)
    records = []
    coco_images = []
    coco_annotations = []
    coco_categories = [
        {"id": 1, "name": "ActiveTuberculosis"},
        {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
    ]
    image_id = 1
    annotation_id = 1

    for split_name, split_size in (("train", 24), ("val", 12)):
        split_names = []
        for index in range(split_size):
            label_name = "tb" if index % 4 == 0 else (
                "health" if index % 2 == 0 else "sick"
            )
            folder = root / "imgs" / label_name
            folder.mkdir(parents=True, exist_ok=True)
            filename = f"{split_name}_{index:03d}_{label_name}.png"
            pixels = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / filename)
            split_names.append(f"imgs/{label_name}/{filename}")
            coco_images.append(
                {"id": image_id, "file_name": f"imgs/{label_name}/{filename}",
                 "width": 64, "height": 64}
            )
            if label_name == "tb":
                coco_annotations.append(
                    {"id": annotation_id, "image_id": image_id,
                     "category_id": 1, "bbox": [12.0, 10.0, 20.0, 18.0],
                     "area": 360.0, "iscrowed": 0}
                )
                annotation_id += 1
            image_id += 1
        (root / f"{split_name}.txt").write_text(
            "\n".join(split_names) + "\n", encoding="utf-8"
        )
        records.extend(split_names)

    annotations_dir = root / "annotations"
    annotations_dir.mkdir(parents=True, exist_ok=True)
    (annotations_dir / "fake_coco.json").write_text(
        json.dumps(
            {
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": coco_categories,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(root)


if __name__ == "__main__":
    main()
