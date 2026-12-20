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
        and "__MACOSX" not in path.parts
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
            if split in re.split(r"[^a-z0-9]+", path.stem.lower())
        ]
        # The archive also ships all_*.txt lists that mix in other TB datasets.
        tbx11k_only = [
            path for path in candidates if path.stem.lower().startswith("tbx11k")
        ]
        candidates = tbx11k_only or candidates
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
    coco_names = set(boxes)
    for path in sorted(root.rglob("*.xml")):
        try:
            tree = ET.parse(path)
        except ET.ParseError:
            continue
        filename = tree.findtext("filename")
        if not filename or Path(filename).name.lower() in coco_names:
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


def print_dataset_overview(dataset_dir: str | Path, sample_lines: int = 5) -> None:
    root = Path(dataset_dir)
    print("Folder tree (number of files directly inside each folder):")
    for path in [root, *sorted(item for item in root.rglob("*") if item.is_dir())]:
        file_count = sum(1 for item in path.iterdir() if item.is_file())
        print(f"  {path.relative_to(root).as_posix()}/ ({file_count} files)")
    print("List files:")
    for path in sorted([*root.rglob("*.txt"), *root.rglob("*.csv")]):
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        print(f"  {path.relative_to(root).as_posix()}: {len(lines)} lines")
        for line in lines[:sample_lines]:
            print(f"    {line[:200]}")
    print("Annotation samples:")
    for pattern in ("*.json", "*.xml"):
        for path in sorted(root.rglob(pattern))[:2]:
            print(f"  {path.relative_to(root).as_posix()}:")
            print(_annotation_sample(path))


def _annotation_sample(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".xml":
        return text[:800]
    payload = json.loads(text)
    if not isinstance(payload, dict):
        return text[:800]
    sample = {
        key: value[:2] if isinstance(value, list) else value
        for key, value in payload.items()
    }
    return json.dumps(sample, indent=2)[:1500]


def _class_counts(records: list[ImageRecord]) -> dict[str, int]:
    counts = Counter(Path(record.image_path).parent.name.lower() for record in records)
    return {name: counts.get(name, 0) for name in CLASS_LABELS}


def _box_types(
    record: ImageRecord, annotations: dict[str, list[dict[str, Any]]]
) -> set[int]:
    name = Path(record.image_path).name.lower()
    return {box["category_id"] for box in annotations.get(name, [])}


def _read_public_splits(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[dict[str, Path], list[ImageRecord], list[ImageRecord]]:
    root = Path(dataset_root)
    split_files = discover_split_files(
        root, config["data"]["train_list"], config["data"]["val_list"]
    )
    train_records = read_split_list(split_files["train"], root, "train")
    val_records = read_split_list(split_files["val"], root, "val")
    overlap = {record.image_path for record in train_records} & {
        record.image_path for record in val_records
    }
    if overlap:
        raise ValueError(f"{len(overlap)} images are in both the train and val lists.")
    return split_files, train_records, val_records


def inspect_dataset(dataset_root: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    root = Path(dataset_root)
    split_files, train_records, val_records = _read_public_splits(root, config)
    annotations = load_annotations(root, config["data"]["annotation_category_ids"])
    expected = config["data"]["expected"]

    type_counts: Counter[str] = Counter()
    for record in train_records + val_records:
        if record.label == 1:
            kinds = _box_types(record, annotations)
            name = {
                frozenset({1}): "active_only",
                frozenset({2}): "latent_only",
                frozenset({1, 2}): "active_and_latent",
                frozenset(): "without_boxes",
            }[frozenset(kinds)]
            type_counts[f"{record.split}_{name}"] += 1

    observed = {
        "folder_images": count_image_folders(root),
        "train": _class_counts(train_records),
        "val": _class_counts(val_records),
        "tb_types": {
            key: type_counts[key] for key in sorted({*expected["tb_types"], *type_counts})
        },
    }
    print("Split lists used:")
    for split, path in split_files.items():
        print(f"  {split}: {path.relative_to(root).as_posix()}")
    mismatches = []
    for group, values in observed.items():
        for key, value in values.items():
            documented = expected[group].get(key, 0)
            status = "OK" if value == documented else "MISMATCH"
            print(f"  {status:8} {group}/{key}: documented {documented}, found {value}")
            if value != documented:
                mismatches.append(f"{group}/{key}")
    if mismatches:
        print(
            f"COUNT CHECK: {len(mismatches)} values differ from the documentation. "
            "Review them before training."
        )
    else:
        print("COUNT CHECK: all documented counts match.")
    return {**observed, "mismatches": mismatches}


def make_public_records(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[
    list[ImageRecord],
    list[ImageRecord],
    dict[str, list[dict[str, Any]]],
    list[dict[str, str]],
]:
    _, train_records, val_records = _read_public_splits(dataset_root, config)
    annotations = load_annotations(
        dataset_root, config["data"]["annotation_category_ids"]
    )
    if not annotations:
        raise ValueError(f"No TB boxes were read from the annotations in {dataset_root}.")
    unannotated = config["data"]["known_unannotated_filename"].lower()
    excluded = []
    kept: dict[str, list[ImageRecord]] = {"train": [], "val": []}
    for record in train_records + val_records:
        if Path(record.image_path).name.lower() == unannotated:
            reason = "no annotation"
        elif _box_types(record, annotations) == {1, 2}:
            reason = "active and latent TB"
        else:
            kept[record.split].append(record)
            continue
        excluded.append(
            {"image_path": record.image_path, "split": record.split, "reason": reason}
        )
    return kept["train"], kept["val"], annotations, excluded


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


def source_and_label(path: str | Path) -> tuple[str, int]:
    # Same file name rules as mmdet/datasets/pipelines/loading.py in the TBX11K code.
    path = Path(path)
    if path.parent.name in CLASS_LABELS:
        return "TBX11K", CLASS_LABELS[path.parent.name]
    if path.name.startswith("MCUCXR"):
        return "Montgomery", int(path.stem[-1] == "1")
    if path.name.startswith("CHNCXR"):
        return "Shenzhen", int(path.stem[-1] == "1")
    if "da+db" in path.parts:
        return "DA+DB", int(path.name.startswith("p"))
    raise ValueError(f"Unknown image source: {path}")


def external_records(dataset_root: str | Path) -> list[ImageRecord]:
    return [
        ImageRecord(str(path), source_and_label(path)[1], "external")
        for path in sorted((Path(dataset_root) / "imgs" / "extra").rglob("*"))
        if path.suffix.lower() in IMAGE_SUFFIXES
    ]


def split_external(
    dataset_root: str | Path, config: dict[str, Any]
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord]]:
    """Return training, tuning and test images from the other sources.

    The archive already divides them into train and val folders. Sources listed in
    extra_sources.training give their train folder to training and tuning. Everything
    else is for testing, including every image of a source that is not listed.
    """
    settings = config["extra_sources"]
    available: dict[str, list[ImageRecord]] = {
        source: [] for source in settings["training"]
    }
    test = []
    for record in external_records(dataset_root):
        source = source_and_label(record.image_path)[0]
        if source in available and Path(record.image_path).parent.name == "train":
            available[source].append(record)
        else:
            test.append(record)
    training, tuning = [], []
    for records in available.values():
        train_part, tuning_part = create_train_tuning_split(
            records, settings["tuning_fraction"], config["project"]["seed"]
        )
        training += train_part
        tuning += tuning_part
    return training, tuning, test


class RandomDownscale:
    """Lower the resolution by a random factor, so that sharpness is not a hint."""

    def __init__(self, smallest: float) -> None:
        self.smallest = smallest

    def __call__(self, image: Image.Image) -> Image.Image:
        factor = float(torch.empty(1).uniform_(self.smallest, 1.0))
        width, height = image.size
        small = image.resize((round(width * factor), round(height * factor)))
        return small.resize((width, height))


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
                    transforms.RandomResizedCrop(
                        image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1)
                    ),
                    transforms.ColorJitter(brightness=0.3, contrast=0.3),
                    transforms.RandomAutocontrast(0.3),
                    transforms.RandomAdjustSharpness(2.5, p=0.3),
                    transforms.RandomApply([RandomDownscale(0.3)], p=0.5),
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
