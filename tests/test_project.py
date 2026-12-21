import importlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch
import yaml
from nbclient import NotebookClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.make_fake_dataset import make_fake_archive
from src.config import DEFAULT_CONFIG_PATH
from src.dataset import (
    TBXrayDataset,
    discover_split_files,
    external_records,
    load_annotations,
    make_public_records,
    source_and_label,
    split_external,
)
from src.download import prepare_dataset
from src.evaluate import choose_sensitivity_threshold, evaluate_final_test
from src.gradcam import box_area_share, pointing_game_hit
from src.duplicates import find_duplicates
from src.model import AverageModel
from src.shortcuts import cover_boxes, keep_frame, move_boxes
from src.train import save_predictions, train_all


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> dict:
    work_dir = tmp_path_factory.mktemp("tbx11k")
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    outputs = work_dir / "outputs"
    settings["paths"].update(
        archive_path=str(make_fake_archive(work_dir)),
        extraction_dir=str(work_dir / "extracted"),
        first_model_metrics_dir=str(work_dir / "first_model"),
        outputs_dir=str(outputs),
        **{
            f"{name}_dir": str(outputs / name)
            for name in ("checkpoints", "metrics", "figures", "gradcam", "yolo")
        },
    )
    settings["models"].update(pretrained=False, image_size=64)
    settings["training"].update(epochs=1, batch_size=8, num_workers=0)
    settings["evaluation"]["bootstrap_samples"] = 50
    settings["shortcuts"].update(image_size=64, batch_size=8, epochs=1)
    settings["yolo"].update(
        weights="yolov8n.yaml", epochs=1, image_size=64, batch_size=8
    )
    config_path = work_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    os.environ["TBX_CONFIG"] = str(config_path)
    return settings


def run_notebook(name: str) -> str:
    notebook = nbformat.read(PROJECT_ROOT / "notebooks" / name, as_version=4)
    notebook.cells = [
        cell
        for cell in notebook.cells
        if "colab-setup" not in cell.metadata.get("tags", [])
    ]
    notebook.cells.insert(
        0,
        nbformat.v4.new_code_cell(
            "import sys\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})"
        ),
    )
    NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    ).execute()
    return "".join(
        output.get("text", "")
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    )


def read_metrics(config: dict, name: str) -> dict:
    path = Path(config["paths"]["metrics_dir"]) / name
    return json.loads(path.read_text(encoding="utf-8"))


def test_threshold_reaches_target_sensitivity() -> None:
    labels = [0] * 5 + [1] * 10
    scores = [0.1, 0.2, 0.3, 0.4, 0.95] + [index / 10 for index in range(1, 11)]
    threshold = choose_sensitivity_threshold(labels, scores, 0.90)
    assert threshold == 0.2
    assert choose_sensitivity_threshold(labels, scores, 1.0) == 0.1


def test_pointing_game() -> None:
    heatmap = np.zeros((64, 64), dtype=np.float32)
    heatmap[20, 40] = 1.0
    assert pointing_game_hit(heatmap, [[35, 15, 45, 25]], (64, 64))
    assert not pointing_game_hit(heatmap, [[15, 35, 25, 45]], (64, 64))
    assert box_area_share([[0, 0, 32, 64], [0, 0, 32, 32]], (64, 64)) == 0.5


def test_image_edits() -> None:
    pixels = np.arange(100, dtype=np.uint8).reshape(10, 10)
    covered = cover_boxes(pixels, [[2, 3, 5, 6]])
    changed = np.argwhere(covered != pixels)
    assert changed.min(axis=0).tolist() == [3, 2]
    assert changed.max(axis=0).tolist() == [5, 4]
    framed = keep_frame(pixels, 0.1)
    assert framed[1:9, 1:9].sum() == 0
    assert (framed[0] == pixels[0]).all()
    rng = np.random.default_rng(0)
    x1, y1, x2, y2 = move_boxes([[0, 0, 6, 10]], (20, 10), rng)[0]
    assert x1 >= 6 and x2 - x1 == 6
    assert move_boxes([[0, 0, 10, 10]], (12, 12), rng) is None


def test_dataset_rules(config: dict) -> None:
    root = prepare_dataset(config)
    split_files = discover_split_files(root)
    assert split_files["train"].name == "TBX11K_train.txt"
    assert split_files["val"].name == "TBX11K_val.txt"
    train, test, _, excluded = make_public_records(root, config)
    assert {Path(item["image_path"]).name: item["reason"] for item in excluded} == {
        "tb1186.png": "active and latent TB",
        "tb1199.png": "no annotation",
        "tb1200.png": "active and latent TB",
    }
    assert (len(train), len(test)) == (36, 19)
    annotations = load_annotations(root, config["data"]["annotation_category_ids"])
    assert len(annotations["tb1188.png"]) == 1


def test_external_split_keeps_montgomery_unseen(config: dict) -> None:
    parts = split_external(prepare_dataset(config), config)
    paths = [{record.image_path for record in part} for part in parts]
    assert [len(part) for part in paths] == [5, 4, 16]
    assert not paths[0] & paths[1] and not (paths[0] | paths[1]) & paths[2]
    for part in paths[:2]:
        assert {source_and_label(path)[0] for path in part} == {"Shenzhen", "DA+DB"}
        assert {source_and_label(path)[1] for path in part} == {0, 1}


def test_augmentation_keeps_the_input_shape(config: dict) -> None:
    records = split_external(prepare_dataset(config), config)[0]
    dataset = TBXrayDataset(records, 64, [0.5] * 3, [0.5] * 3, augment=True)
    for _ in range(20):
        assert dataset[0][0].shape == (3, 64, 64)


def test_average_model() -> None:
    members = [torch.nn.Linear(4, 2), torch.nn.Linear(4, 2)]
    inputs = torch.rand(3, 4)
    expected = sum(member(inputs).softmax(dim=1) for member in members) / 2
    assert torch.allclose(AverageModel(members)(inputs).softmax(dim=1), expected)


def test_duplicates_are_found_under_another_name(config: dict, tmp_path: Path) -> None:
    train, test, _, _ = make_public_records(prepare_dataset(config), config)
    copy = tmp_path / "renamed.png"
    copy.write_bytes(Path(train[3].image_path).read_bytes())
    table = find_duplicates(train, [*test, replace(train[3], image_path=str(copy))])
    found = dict(zip(table["test_image"], table["closest_seen_image"]))
    assert table["identical"].sum() == 2
    assert found[str(copy)] == train[3].image_path
    duplicate = next(path for path in found if path.endswith("sval0000.png"))
    assert found[duplicate].endswith("strain0000.png")


def test_notebooks_in_order(config: dict) -> None:
    output = run_notebook("01_data_download_and_check.ipynb")
    assert "COUNT CHECK" in output

    run_notebook("02_classification.ipynb")
    summary = read_metrics(config, "training_summary.json")
    assert (len(summary["runs"]), len(summary["candidates"])) == (3, 7)
    for run, candidate in zip(summary["runs"], summary["candidates"]):
        assert candidate["tuning_auc"] == pytest.approx(run["tuning_auc"])
    assert "1 epochs already done" in run_notebook("02_classification.ipynb")

    first_model_dir = Path(config["paths"]["first_model_metrics_dir"])
    first_model_dir.mkdir()
    (first_model_dir / "final_test_metrics.json").write_text('{"threshold": 0.5}')
    save_predictions(
        external_records(prepare_dataset(config)),
        [0.4, 0.6, 0.5, 0.3, 0.7] * 5,
        first_model_dir / "external_predictions.csv",
    )
    output = run_notebook("07_external_check.ipynb")
    assert "Montgomery, 1: 4" in output
    assert "Identical to a training or tuning image: 1" in output
    external = read_metrics(config, "external_metrics.json")
    assert sum(external["Montgomery"]["first"]["confusion"].values()) == 8
    assert sum(external["Shenzhen"]["new"]["confusion"].values()) == 4
    assert "Using the saved external predictions" in run_notebook("07_external_check.ipynb")

    run_notebook("03_evaluation.ipynb")
    first = read_metrics(config, "final_test_metrics.json")
    assert sum(first["confusion"].values()) == 18
    assert "Using the saved final test predictions" in run_notebook("03_evaluation.ipynb")
    assert read_metrics(config, "final_test_metrics.json") == first
    with pytest.raises(RuntimeError, match="already started"):
        train_all(prepare_dataset(config), config)

    predictions = Path(config["paths"]["metrics_dir"]) / "final_test_predictions.csv"
    predictions.unlink()
    _, test_records, _, _ = make_public_records(prepare_dataset(config), config)
    assert evaluate_final_test(test_records, config)["confusion"] == first["confusion"]

    run_notebook("04_gradcam.ipynb")
    assert read_metrics(config, "pointing_game.json")["tb_images"] == 7

    run_notebook("05_detection_yolo.ipynb")
    (Path(config["paths"]["metrics_dir"]) / "yolo_metrics.json").unlink()
    run_notebook("05_detection_yolo.ipynb")
    assert 0.0 <= read_metrics(config, "yolo_metrics.json")["final_test_map50"] <= 1.0

    run_notebook("08_shortcut_check.ipynb")
    assert set(read_metrics(config, "shortcut_views.json")) == {"full", "frame_only", "tiny"}

    app = importlib.import_module("app.app")
    image = Image.fromarray(np.full((200, 300, 3), 90, dtype=np.uint8))
    text, overlay, boxed = app.analyze_xray(image)
    assert "not a diagnosis" in text
    assert overlay.shape == (200, 300, 3)
    assert boxed.size == (300, 200)
    app.demo.launch(prevent_thread_lock=True, share=False)
    app.demo.close()
    example = external_records(prepare_dataset(config))[0].image_path
    assert app.build_demo([example]).examples == [[example]]
