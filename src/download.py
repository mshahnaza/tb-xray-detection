import zipfile
from pathlib import Path
from typing import Any

from src.dataset import find_dataset_root


def download_and_extract(config: dict[str, Any]) -> Path:
    archive_path = Path(config["paths"]["archive_path"])
    extraction_dir = Path(config["paths"]["extraction_dir"])
    complete_marker = extraction_dir / ".extraction_complete"
    if complete_marker.is_file():
        print("Using the images already extracted to", extraction_dir)
        return extraction_dir

    if archive_path.is_file():
        print("Using the archive already on Drive:", archive_path)
    else:
        import gdown

        archive_path.parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=config["paths"]["archive_id"], output=str(archive_path))
    if not zipfile.is_zipfile(archive_path):
        raise RuntimeError(
            f"{archive_path} is missing or is not a complete zip file. "
            "Delete it if it exists and run this cell again."
        )

    print("Extracting to", extraction_dir)
    extraction_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(extraction_dir)
    complete_marker.touch()
    return extraction_dir


def prepare_dataset(config: dict[str, Any]) -> Path:
    return find_dataset_root(download_and_extract(config))
