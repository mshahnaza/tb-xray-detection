import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SPLIT_COUNTS = {
    "train": {"health": 12, "sick": 12, "tb": 14},
    "val": {"health": 6, "sick": 6, "tb": 8},
}
CATEGORIES = [
    {"id": 1, "name": "ActiveTuberculosis"},
    {"id": 2, "name": "ObsoletePulmonaryTuberculosis"},
    {"id": 3, "name": "PulmonaryTuberculosis"},
]
IMAGE_SIZE = 96


def _write_image(path: Path, rng: np.random.Generator, box: list[int] | None) -> None:
    pixels = rng.integers(40, 120, (IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    if box:
        x, y, width, height = box
        pixels[y : y + height, x : x + width] += 120
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def _write_xml(path: Path, filename: str, objects: list[tuple[str, list[int]]]) -> None:
    entries = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{x}</xmin><ymin>{y}</ymin>"
        f"<xmax>{x + width}</xmax><ymax>{y + height}</ymax></bndbox></object>"
        for name, (x, y, width, height) in objects
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"<annotation><filename>{filename}</filename>{entries}</annotation>",
        encoding="utf-8",
    )


def make_fake_archive(target_dir: Path) -> Path:
    rng = np.random.default_rng(42)
    root = target_dir / "source" / "TBX11K"
    names = {name["id"]: name["name"] for name in CATEGORIES}
    tb_number = 1185
    lists: dict[str, list[str]] = {}
    for split, counts in SPLIT_COUNTS.items():
        images, annotations, lines = [], [], []
        for class_name, count in counts.items():
            for index in range(count):
                if class_name == "tb":
                    tb_number += 1
                    stem = f"tb{tb_number:04d}"
                else:
                    stem = f"{class_name[0]}{split}{index:04d}"
                filename = f"{class_name}/{stem}.png"
                boxes = []
                if class_name == "tb" and stem != "tb1199":
                    for category in {0: [1, 2], 1: [2]}.get(index, [1]):
                        x, y = (int(value) for value in rng.integers(5, 55, 2))
                        boxes.append((category, [x, y, 30, 30]))
                _write_image(root / "imgs" / filename, rng, boxes[0][1] if boxes else None)
                lines.append(filename)
                image_id = len(images) + 1
                images.append(
                    {
                        "id": image_id,
                        "file_name": filename,
                        "width": IMAGE_SIZE,
                        "height": IMAGE_SIZE,
                    }
                )
                for category, box in boxes:
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": image_id,
                            "category_id": category,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                        }
                    )
                if boxes:
                    _write_xml(
                        root / "annotations" / "xml" / f"{stem}.xml",
                        filename,
                        [(names[category], box) for category, box in boxes],
                    )
        lists[split] = lines
        json_path = root / "annotations" / "json" / f"TBX11K_{split}.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(
                {
                    "images": images,
                    "annotations": annotations,
                    "categories": CATEGORIES,
                }
            ),
            encoding="utf-8",
        )

    # TBX11K has a few identical images in train and val under different names.
    (root / "imgs" / "sick" / "sval0000.png").write_bytes(
        (root / "imgs" / "sick" / "strain0000.png").read_bytes()
    )
    _write_image(root / "imgs" / "extra" / "da+db" / "train" / "n9.png", rng, None)
    for index in range(8):
        label = index % 2
        box = [20, 20, 30, 30] if label else None
        split = "train" if index < 4 else "val"
        for folder, name in (
            ("mc+shenzhen", f"MCUCXR_{index:04d}_{label}.png"),
            ("mc+shenzhen", f"CHNCXR_{index:04d}_{label}.png"),
            ("da+db", f"{'p' if label else 'n'}{index}.png"),
        ):
            _write_image(root / "imgs" / "extra" / folder / split / name, rng, box)
    _write_image(root / "imgs" / "test" / "t0001.png", rng, None)
    lists["trainval"] = lists["train"] + lists["val"]
    (root / "lists").mkdir()
    for name, lines in lists.items():
        (root / "lists" / f"TBX11K_{name}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        (root / "lists" / f"all_{name}.txt").write_text(
            "\n".join([*lines, "extra/da+db/train/n9.png"]) + "\n", encoding="utf-8"
        )
    (root / "lists" / "all_test.txt").write_text("test/t0001.png\n", encoding="utf-8")
    (root / "README.md").write_text("Fake TBX11K copy for tests.\n", encoding="utf-8")

    archive_path = target_dir / "TBX11K.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in sorted(root.rglob("*")):
            archive.write(path, path.relative_to(root.parent))
    return archive_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target_dir", type=Path, help="an empty folder outside the repo")
    print(make_fake_archive(parser.parse_args().target_dir))
