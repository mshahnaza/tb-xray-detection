import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.dataset import (
    TBXrayDataset,
    create_train_tuning_split,
    read_split_list,
    discover_split_files,
)
from src.evaluate import (
    bootstrap_auc_interval,
    choose_sensitivity_threshold,
    classification_metrics,
)
from src.gradcam import pointing_game_hit


@pytest.fixture(scope="session")
def fake_dataset() -> Path:
    root = PROJECT_ROOT / ".test-data" / "tbx11k"
    if not root.exists():
        subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / "make_fake_dataset.py")],
            check=True,
        )
    return root


def test_split_and_dataset(fake_dataset: Path) -> None:
    config = load_config()
    split_files = discover_split_files(fake_dataset)
    train_records = read_split_list(split_files["train"], fake_dataset, "train")
    val_records = read_split_list(split_files["val"], fake_dataset, "val")
    assert len(train_records) == 24
    assert len(val_records) == 12
    training, tuning = create_train_tuning_split(
        train_records, tuning_fraction=0.15, seed=42
    )
    assert len(training) + len(tuning) == len(train_records)
    assert len(training) >= len(tuning)
    dataset = TBXrayDataset(
        tuning,
        image_size=64,
        mean=config["models"]["imagenet_mean"],
        std=config["models"]["imagenet_std"],
        augment=True,
    )
    tensor, label, path = dataset[0]
    assert tensor.shape == (3, 64, 64)
    assert label in (0, 1)
    assert Path(path).is_file()


def test_threshold_and_metrics() -> None:
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    probabilities = [0.05, 0.15, 0.25, 0.35, 0.55, 0.65, 0.75, 0.85]
    threshold = choose_sensitivity_threshold(labels, probabilities, 0.90)
    assert threshold <= 0.55
    metrics = classification_metrics(
        labels, probabilities, threshold,
        bootstrap_samples=100, confidence_level=0.95, seed=42,
    )
    assert 0.0 <= metrics["sensitivity"] <= 1.0
    assert 0.0 <= metrics["specificity"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    ci_low, ci_high = bootstrap_auc_interval(
        labels, probabilities, 100, 0.95, 42
    )
    assert 0.0 <= ci_low <= ci_high <= 1.0


def test_pointing_game() -> None:
    heatmap = np.zeros((64, 64), dtype=np.float32)
    heatmap[20, 20] = 1.0
    assert pointing_game_hit(heatmap, [[10, 10, 30, 30]], (64, 64))
    assert not pointing_game_hit(heatmap, [[40, 40, 60, 60]], (64, 64))
