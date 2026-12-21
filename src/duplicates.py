import hashlib
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import ImageRecord, source_and_label


def _describe(record: ImageRecord) -> tuple[str, np.ndarray]:
    with Image.open(record.image_path) as image:
        gray = image.convert("L")
    small = np.asarray(gray.resize((32, 32), Image.Resampling.BOX), dtype=np.float32)
    small = small.flatten() - small.mean()
    return hashlib.sha256(gray.tobytes()).hexdigest(), small / np.linalg.norm(small)


def find_duplicates(
    seen_records: list[ImageRecord], test_records: list[ImageRecord]
) -> pd.DataFrame:
    """Find the most similar training or tuning image for every test image."""
    seen = {record.image_path: _describe(record) for record in seen_records}
    seen_paths = list(seen)
    seen_hashes = {digest for digest, _ in seen.values()}
    seen_vectors = np.stack([vector for _, vector in seen.values()])
    rows = []
    for record in test_records:
        digest, vector = _describe(record)
        similarity = seen_vectors @ vector
        closest = int(similarity.argmax())
        rows.append(
            {
                "test_image": record.image_path,
                "closest_seen_image": seen_paths[closest],
                "similarity": float(similarity[closest]),
                "identical": digest in seen_hashes,
            }
        )
    return pd.DataFrame(rows).sort_values("similarity", ascending=False)


def duplicates_path(config: dict[str, Any]) -> Path:
    return Path(config["paths"]["metrics_dir"]) / "duplicates.csv"


def drop_duplicates(
    records: list[ImageRecord], config: dict[str, Any]
) -> list[ImageRecord]:
    path = duplicates_path(config)
    if not path.is_file():
        raise RuntimeError("Run notebook 07 first: it looks for duplicates.")
    table = pd.read_csv(path)
    identical = set(table.loc[table["identical"], "test_image"])
    kept = [record for record in records if record.image_path not in identical]
    print(f"Left out {len(records) - len(kept)} test images that are also training or tuning images.")
    return kept


def describe_duplicates(table: pd.DataFrame) -> pd.DataFrame:
    identical = table[table["identical"]]
    return pd.DataFrame(
        {
            "test_image": [
                f"{source_and_label(path)[0]}/{Path(path).parent.name}"
                for path in identical["test_image"]
            ],
            "seen_image": [
                f"{source_and_label(path)[0]}/{Path(path).parent.name}"
                for path in identical["closest_seen_image"]
            ],
        }
    ).value_counts()


def show_closest_pairs(table: pd.DataFrame, count: int) -> None:
    pairs = table.head(count)
    figure, axes = plt.subplots(2, len(pairs), figsize=(3 * len(pairs), 6.6))
    for column, row in enumerate(pairs.itertuples()):
        for axis, path in zip(axes[:, column], (row.test_image, row.closest_seen_image)):
            with Image.open(path) as image:
                axis.imshow(image.convert("L"), cmap="gray")
            axis.set_title(Path(path).name, fontsize=8)
            axis.axis("off")
    figure.suptitle("Top: test images. Bottom: the most similar training or tuning images")
    figure.tight_layout()
    plt.show()
