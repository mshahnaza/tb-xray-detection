import csv
import json
import re
import shlex
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
CLASS_LABELS = {"health": 0, "sick": 0, "tb": 1}
CLASS_NAMES = {0: "non_tb", 1: "tb"}


@dataclass(frozen=True)
class ImageRecord:
    image_path: str
    label: int
    split: str


def find_image_files(dataset_root: str | Path) -> list[Path]:
    root = Path(dataset_root)
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.parent.name.lower() in CLASS_LABELS
    )


def find_dataset_root(extraction_dir: str | Path) -> Path:
    extraction = Path(extraction_dir)
    candidates = [
        path
        for path in [extraction, *extraction.rglob("*")]
        if path.is_dir()
        and all((path / "imgs" / name).is_dir() for name in CLASS_LABELS)
        and (path / "annotations").is_dir()
    ]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one TBX11K root below {extraction}, found "
            f"{[str(path) for path in candidates]}"
        )
    return candidates[0]


def count_image_folders(dataset_root: str | Path) -> dict[str, int]:
    counts = Counter(path.parent.name.lower() for path in find_image_files(dataset_root))
    return {name: counts.get(name, 0) for name in CLASS_LABELS}


def discover_split_files(
    dataset_root: str | Path,
    configured_train: str | None = None,
    configured_val: str | None = None,
) -> dict[str, Path]:
    root = Path(dataset_root)
    all_files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".txt", ".csv"}
    )
    selected: dict[str, Path] = {}
    settings = {"train": configured_train, "val": configured_val}
    for split, configured in settings.items():
        if configured:
            path = root / configured
            if not path.is_file():
                raise FileNotFoundError(f"Configured {split} split list not found: {path}")
            selected[split] = path
            continue
        candidates = [
            path
            for path in all_files
            if split in path.stem.lower()
            or (split == "val" and "valid" in path.stem.lower())
        ]
        if len(candidates) != 1:
            names = [str(path.relative_to(root)) for path in candidates]
            raise ValueError(
                f"Expected exactly one {split} list file, found {len(candidates)}: "
                f"{names}. Set data.{split}_list in configs/config.yaml."
            )
        selected[split] = candidates[0]
    if selected["train"] == selected["val"]:
        raise ValueError("Train and val split lists resolve to the same file.")
    return selected


def _image_index(dataset_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_relative: dict[str, Path] = {}
    duplicates: set[str] = set()
    for path in find_image_files(dataset_root):
        name = path.name.lower()
        if name in by_name:
            duplicates.add(name)
        else:
            by_name[name] = path
        by_relative[path.relative_to(dataset_root).as_posix().lower()] = path
    for name in duplicates:
        del by_name[name]
    return by_name, by_relative


def _tokens(line: str, delimiter: str | None) -> list[str]:
    if delimiter == ",":
        return next(csv.reader([line]))
    return shlex.split(line)


def read_split_list(
    split_path: str | Path, dataset_root: str | Path, split_name: str
) -> list[ImageRecord]:
    root = Path(dataset_root)
    path = Path(split_path)
    by_name, by_relative = _image_index(root)
    delimiter = "," if path.suffix.lower() == ".csv" else None
    records: list[ImageRecord] = []
    seen: set[str] = set()
    unresolved: list[str] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        fields = _tokens(line, delimiter)
        image_fields = [
            field.strip().strip("\"'")
            for field in fields
            if Path(field.strip().strip("\"'")).suffix.lower() in IMAGE_SUFFIXES
        ]
        if len(image_fields) != 1:
            unresolved.append(f"{line_number}: {raw_line}")
            continue
        listed = image_fields[0].replace("\\", "/").lstrip("./").lower()
        image_path = by_relative.get(listed)
        if image_path is None:
            image_path = by_name.get(Path(listed).name)
        if image_path is None:
            unresolved.append(f"{line_number}: {raw_line}")
            continue
        key = str(image_path.resolve())
        if key in seen:
            raise ValueError(f"Duplicate image in {split_name} list at line {line_number}.")
        seen.add(key)
        class_name = image_path.parent.name.lower()
        records.append(
            ImageRecord(str(image_path), CLASS_LABELS[class_name], split_name)
        )
    if unresolved:
        preview = "\n".join(unresolved[:5])
        raise ValueError(
            f"Could not resolve {len(unresolved)} lines in {split_name} list "
            f"{path} to a unique image path. Examples:\n{preview}"
        )
    if not records:
        raise ValueError(f"No images were read from {split_name} list: {path}")
    return records


def _category_type(category_id: Any, category_name: str, category_ids: dict[str, int]) -> int | None:
    name = re.sub(r"[^a-z]", "", str(category_name).lower())
    active_name = {"activetuberculosis", "activetb"}
    latent_name = {"obsoletepulmonarytuberculosis", "latenttuberculosis", "latenttb"}
    if category_id == category_ids["active"] or name in active_name:
        return 1
    if category_id == category_ids["latent"] or name in latent_name:
        return 2
    return None


def load_annotations(
    dataset_root: str | Path, category_ids: dict[str, int]
) -> dict[str, list[dict[str, Any]]]:
    root = Path(dataset_root)
    boxes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(root.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(payload, dict) or not {
            "images",
            "annotations",
            "categories",
        }.issubset(payload):
            continue
        categories = {
            category["id"]: category.get("name", "")
            for category in payload["categories"]
        }
        image_names = {
            image["id"]: Path(image.get("file_name", "")).name
            for image in payload["images"]
        }
        for annotation in payload["annotations"]:
            image_name = image_names.get(annotation.get("image_id"))
            if not image_name:
                continue
            category_id = annotation.get("category_id")
            category_name = categories.get(category_id, "")
            kind = _category_type(category_id, category_name, category_ids)
            bbox = annotation.get("bbox")
            if kind is None or not bbox or len(bbox) != 4:
                continue
            x, y, width, height = (float(value) for value in bbox)
            boxes[image_name.lower()].append(
                {
                    "xyxy": [x, y, x + width, y + height],
                    "category_id": kind,
                    "source": "coco",
                }
            )
    for path in sorted(root.rglob("*.xml")):
        try:
            tree = ET.parse(path)
        except ET.ParseError:
            continue
        filename = tree.findtext("filename")
        if not filename:
            continue
        for obj in tree.findall(".//object"):
            kind = _category_type(None, obj.findtext("name", ""), category_ids)
            bounds = obj.find("bndbox")
            if kind is None or bounds is None:
                continue
            values = [
                bounds.findtext(key)
                for key in ("xmin", "ymin", "xmax", "ymax")
            ]
            if any(value is None for value in values):
                continue
            boxes[Path(filename).name.lower()].append(
                {
                    "xyxy": [float(value) for value in values],
                    "category_id": kind,
                    "source": "xml",
                }
            )
    for name, entries in boxes.items():
        unique: dict[tuple[Any, ...], dict[str, Any]] = {}
        for entry in entries:
            key = (entry["category_id"], *[round(value, 3) for value in entry["xyxy"]])
            unique[key] = entry
        boxes[name] = list(unique.values())
    return dict(boxes)


def inspect_dataset(
    dataset_root: str | Path,
    config: dict[str, Any],
    print_details: bool = True,
) -> dict[str, Any]:
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {root}")
    split_files = discover_split_files(
        root,
        config["data"].get("train_list"),
        config["data"].get("val_list"),
    )
    train_records = read_split_list(split_files["train"], root, "train")
    val_records = read_split_list(split_files["val"], root, "val")
    category_ids = config["data"]["annotation_category_ids"]
    annotations = load_annotations(root, category_ids)
    image_files = find_image_files(root)

    def class_counts(records: list[ImageRecord]) -> dict[str, int]:
        counts = Counter(
            Path(record.image_path).parent.name.lower() for record in records
        )
        return {name: counts.get(name, 0) for name in CLASS_LABELS}

    all_public = train_records + val_records
    public_names = {Path(record.image_path).name.lower() for record in all_public}
    tb_records = [
        record for record in all_public if record.label == 1
    ]
    type_counts = Counter()
    for record in tb_records:
        name = Path(record.image_path).name.lower()
        kinds = {box["category_id"] for box in annotations.get(name, [])}
        if kinds == {1}:
            type_counts[f"{record.split}_active_only"] += 1
        elif kinds == {2}:
            type_counts[f"{record.split}_latent_only"] += 1
        elif kinds == {1, 2}:
            type_counts[f"{record.split}_active_and_latent"] += 1
        else:
            type_counts[f"{record.split}_unannotated_or_uncertain"] += 1
    dual_names = {
        name
        for name in public_names
        if {box["category_id"] for box in annotations.get(name, [])} == {1, 2}
    }
    known_name = config["data"]["expected"]["known_unannotated_filename"].lower()
    known_images = [path for path in image_files if path.name.lower() == known_name]
    archive_counts = count_image_folders(root)
    observed = {
        "archive_counts": archive_counts,
        "train_counts": class_counts(train_records),
        "val_counts": class_counts(val_records),
        "public_counts": class_counts(all_public),
        "train_total": len(train_records),
        "val_total": len(val_records),
        "public_tb_types": dict(type_counts),
        "public_images_with_both_tb_types": len(dual_names),
        "known_unannotated_images_found": len(known_images),
        "known_unannotated_has_boxes": any(
            path.name.lower() in annotations for path in known_images
        ),
        "image_file_count": len(image_files),
        "split_files": {
            key: str(value.relative_to(root)) for key, value in split_files.items()
        },
        "annotation_image_count": len(annotations),
        "annotation_box_counts": dict(
            Counter(
                f"category_{box['category_id']}"
                for entries in annotations.values()
                for box in entries
            )
        ),
    }
    mismatches: list[str] = []
    expected = config["data"]["expected"]
    for key, value in expected["archive_images"].items():
        if archive_counts[key] != value:
            mismatches.append(
                f"archive {key}: expected {value}, observed {archive_counts[key]}"
            )
    for split in ("train", "val"):
        expected_counts = expected[f"public_{split}"]
        actual_counts = observed[f"{split}_counts"]
        for key, value in expected_counts.items():
            if actual_counts[key] != value:
                mismatches.append(
                    f"{split} {key}: expected {value}, observed {actual_counts[key]}"
                )
    for key, value in expected["public_total"].items():
        if observed["public_counts"][key] != value:
            mismatches.append(
                f"public {key}: expected {value}, observed {observed['public_counts'][key]}"
            )
    if observed["train_total"] != sum(expected["public_train"].values()):
        mismatches.append(
            f"train total: expected {sum(expected['public_train'].values())}, "
            f"observed {observed['train_total']}"
        )
    if observed["val_total"] != sum(expected["public_val"].values()):
        mismatches.append(
            f"val total: expected {sum(expected['public_val'].values())}, "
            f"observed {observed['val_total']}"
        )
    for key, value in expected["public_tb_types"].items():
        if type_counts[key] != value:
            mismatches.append(
                f"{key}: expected {value}, observed {type_counts[key]}"
            )
    if observed["public_images_with_both_tb_types"] != expected[
        "public_images_with_both_tb_types"
    ]:
        mismatches.append(
            "public active-and-latent image count: expected "
            f"{expected['public_images_with_both_tb_types']}, observed "
            f"{observed['public_images_with_both_tb_types']}"
        )
    if len(known_images) != 1 or observed["known_unannotated_has_boxes"]:
        mismatches.append(
            f"Known unannotated image check failed for {known_name}: "
            f"found {len(known_images)}, has_boxes="
            f"{observed['known_unannotated_has_boxes']}"
        )
    observed["mismatches"] = mismatches

    if print_details:
        print(f"Dataset root: {root}")
        print("Directory tree:")
        for path in sorted(root.rglob("*")):
            if path.is_dir():
                print(f"  {path.relative_to(root).as_posix()}/")
        print("Split-list files:")
        for path in sorted(
            item
            for item in root.rglob("*")
            if item.is_file() and item.suffix.lower() in {".txt", ".csv"}
        ):
            print(f"  {path.relative_to(root).as_posix()}")
        for split, path in split_files.items():
            print(f"{split} list sample from {path.relative_to(root)}:")
            print("\n".join(path.read_text(encoding="utf-8-sig").splitlines()[:5]))
        annotation_paths = sorted(root.rglob("*.json")) + sorted(root.rglob("*.xml"))
        print("Annotation samples:")
        for path in annotation_paths[:3]:
            content = path.read_text(encoding="utf-8", errors="replace")
            print(f"  {path.relative_to(root)}: {content[:500]}")
        print("Observed counts:")
        print(json.dumps(observed, indent=2, sort_keys=True))
        if mismatches:
            print("COUNT CHECK: MISMATCH")
            for mismatch in mismatches:
                print(f"  - {mismatch}")
        else:
            print("COUNT CHECK: all documented counts match")
    if mismatches:
        raise RuntimeError(
            "TBX11K verification failed. Review the counts and list files before "
            "training; see the mismatch messages above."
        )
    return observed


def make_public_records(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[list[ImageRecord], list[ImageRecord], dict[str, list[dict[str, Any]]]]:
    root = Path(dataset_root)
    split_files = discover_split_files(
        root,
        config["data"].get("train_list"),
        config["data"].get("val_list"),
    )
    train_records = read_split_list(split_files["train"], root, "train")
    val_records = read_split_list(split_files["val"], root, "val")
    annotations = load_annotations(
        root, config["data"]["annotation_category_ids"]
    )
    dual_names = {
        Path(record.image_path).name.lower()
        for record in train_records + val_records
        if record.label == 1
        and {box["category_id"] for box in annotations.get(
            Path(record.image_path).name.lower(), []
        )} == {1, 2}
    }
    train_records = [
        record
        for record in train_records
        if Path(record.image_path).name.lower() not in dual_names
    ]
    val_records = [
        record
        for record in val_records
        if Path(record.image_path).name.lower() not in dual_names
    ]
    return train_records, val_records, annotations


def create_train_tuning_split(
    train_records: list[ImageRecord], tuning_fraction: float, seed: int
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    labels = [record.label for record in train_records]
    train, tuning = train_test_split(
        train_records,
        test_size=tuning_fraction,
        random_state=seed,
        stratify=labels,
    )
    return list(train), list(tuning)


class TBXrayDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        image_size: int,
        mean: list[float],
        std: list[float],
        augment: bool = False,
    ) -> None:
        self.records = records
        operations: list[Any] = [transforms.Resize((image_size, image_size))]
        if augment:
            operations.extend(
                [
                    transforms.RandomRotation(10),
                    transforms.ColorJitter(brightness=0.1, contrast=0.1),
                ]
            )
        operations.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        record = self.records[index]
        with Image.open(record.image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, record.label, record.image_path


def records_to_dicts(records: list[ImageRecord]) -> list[dict[str, Any]]:
    return [asdict(record) for record in records]


def records_from_dicts(records: list[dict[str, Any]]) -> list[ImageRecord]:
    return [ImageRecord(**record) for record in records]
