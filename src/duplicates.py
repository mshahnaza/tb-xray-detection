import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import ImageRecord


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
