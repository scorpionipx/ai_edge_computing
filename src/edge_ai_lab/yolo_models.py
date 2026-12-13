"""Pretrained YOLO models offered for training in L5, and their download.

The stand works without internet, so the models are downloaded in advance
into one folder shared by all accounts (see :func:`default_models_dir`)::

    python -m edge_ai_lab.yolo_models download        # every model + font
    python -m edge_ai_lab.yolo_models list

The lightest model is always the suggested one: on the Raspberry Pi 5 CPU it
trains and runs several times faster than the larger ones.
"""

import argparse
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

MODELS_ENV = "EDGE_AI_LAB_MODELS"


@dataclass(frozen=True)
class YoloModel:
    """A pretrained detection model (COCO, 80 classes)."""

    file: str
    family: str
    size: str  # n, s, m ...
    params_m: float  # millions of parameters
    download_mb: float

    @property
    def name(self) -> str:
        """Return the display name, e.g. ``YOLO26n``."""
        return f"{self.family}{self.size}"


# Parameter counts and file sizes measured with Ultralytics 8.4.
MODELS = (
    YoloModel("yolo26n.pt", "YOLO26", "n", 2.6, 5.5),
    YoloModel("yolo11n.pt", "YOLO11", "n", 2.6, 5.6),
    YoloModel("yolo26s.pt", "YOLO26", "s", 10.0, 20.4),
    YoloModel("yolo26m.pt", "YOLO26", "m", 21.9, 44.3),
)


def by_weight(models: Iterable[YoloModel] = MODELS) -> list[YoloModel]:
    """Return the models from the lightest to the heaviest."""
    return sorted(models, key=lambda m: (m.params_m, m.download_mb))


def lightest(models: Iterable[YoloModel] = MODELS) -> YoloModel:
    """Return the model to suggest: the one with the fewest parameters."""
    return by_weight(models)[0]


def find(file: str) -> YoloModel | None:
    """Return the catalogue entry for a model file name."""
    return next((m for m in MODELS if m.file == file), None)


def default_models_dir() -> Path:
    """Return the shared folder of the downloaded models.

    ``$EDGE_AI_LAB_MODELS`` if set, otherwise ``modele_yolo`` in the
    application's data folder (next to the students' accounts).
    """
    if os.environ.get(MODELS_ENV):
        return Path(os.environ[MODELS_ENV])
    from PyQt6.QtCore import QCoreApplication, QStandardPaths

    from edge_ai_lab.app import APPLICATION_NAME, ORGANIZATION_NAME

    if not QCoreApplication.applicationName().startswith(APPLICATION_NAME):
        # command line: use the same folder as the application
        QCoreApplication.setOrganizationName(ORGANIZATION_NAME)
        QCoreApplication.setApplicationName(APPLICATION_NAME)
    location = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(location)) / "modele_yolo"


def model_path(model: YoloModel, folder: Path) -> Path:
    """Return where ``model`` is stored."""
    return folder / model.file


def is_downloaded(model: YoloModel, folder: Path) -> bool:
    """Return whether the model file is present."""
    return model_path(model, folder).is_file()


def ultralytics_available() -> bool:
    """Return whether Ultralytics (needed to download and train) is installed."""
    import importlib.util

    return importlib.util.find_spec("ultralytics") is not None


def download(
    models: Iterable[YoloModel], folder: Path, log: Callable[[str], None] = print
) -> list[Path]:
    """Download the models and the font Ultralytics uses in its plots."""
    from ultralytics.utils.checks import check_font
    from ultralytics.utils.downloads import attempt_download_asset

    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for model in models:
        target = model_path(model, folder)
        if not target.is_file():
            log(f"{model.file} …")
            attempt_download_asset(str(target))
        log(f"{model.file}: {target.stat().st_size / 1e6:.1f} MB")
        paths.append(target)
    check_font("Arial.ttf")  # kept in Ultralytics' settings folder
    return paths


def main(argv: list[str] | None = None) -> None:
    """Command line: ``list`` the models or ``download`` them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, help="models folder")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the models and whether they are present")
    get = commands.add_parser("download", help="download models (default: all)")
    get.add_argument("files", nargs="*", help="e.g. yolo26n.pt")
    args = parser.parse_args(argv)
    folder = args.dir or default_models_dir()
    if args.command == "list":
        suggested = lightest()
        for model in by_weight():
            state = "ok" if is_downloaded(model, folder) else "--"
            mark = "  (suggested)" if model == suggested else ""
            print(
                f"[{state}] {model.file:<12} {model.params_m:5.1f} M params"
                f" {model.download_mb:6.1f} MB{mark}"
            )
        print(f"Folder: {folder}")
        return
    wanted = [find(f) for f in args.files] if args.files else list(MODELS)
    if None in wanted:
        parser.error(f"unknown model; choose from {[m.file for m in MODELS]}")
    if not ultralytics_available():
        parser.exit(2, "Ultralytics is not installed: pip install ultralytics\n")
    download([m for m in wanted if m is not None], folder)
    print(f"Folder: {folder}")


if __name__ == "__main__":
    main()
