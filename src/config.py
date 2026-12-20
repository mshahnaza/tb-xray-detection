from pathlib import Path
from typing import Any

import yaml


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return config


def make_output_dirs(config: dict[str, Any]) -> None:
    for key in (
        "outputs_dir",
        "checkpoints_dir",
        "metrics_dir",
        "figures_dir",
        "gradcam_dir",
        "yolo_dir",
    ):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
