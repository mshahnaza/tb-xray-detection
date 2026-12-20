import os
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "config.yaml"


def load_config() -> dict[str, Any]:
    path = Path(os.environ.get("TBX_CONFIG", DEFAULT_CONFIG_PATH))
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("checkpoints_dir", "metrics_dir", "figures_dir", "gradcam_dir", "yolo_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
    return config
