"""Students' own image datasets for L5: import, classes, annotations, split.

A dataset is a folder in the student's workspace (``L5/seturi/<name>``) with
the images, a YOLO label file next to each annotated image (``img.txt``,
empty for an image without objects) and the class names in ``clase.txt`` –
the format of the L5 guide's annotator, so the guide's scripts work on it
too. :func:`make_split` copies the annotated images into the
``train``/``val``/``test`` structure and ``data.yaml`` expected by YOLO.
"""

import hashlib
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from edge_ai_lab.preprocessing.images import (
    CLASSES_FILE,
    IMAGE_TYPES,
    SUBSETS,
    class_names,
    list_images,
)

DATASETS_DIR = "seturi"
SPLIT_DIR = "split"
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
CLASS_PATTERN = re.compile(r"[^\s]{1,40}")
MAX_SIDE = 1280  # imported photos are reduced to this size by default


class DatasetError(Exception):
    """A user-facing problem; ``key`` is the translation key of the message."""

    def __init__(self, key: str, **details: object):
        super().__init__(key)
        self.key = key
        self.details = details


@dataclass
class Summary:
    """Counts describing a dataset."""

    images: int = 0
    annotated: int = 0  # images with a label file (possibly empty)
    background: int = 0  # annotated images without objects
    boxes: Counter[int] = field(default_factory=Counter)
    invalid: list[str] = field(default_factory=list)  # "file:line" of bad rows

    @property
    def unannotated(self) -> int:
        """Return how many images have no label file yet."""
        return self.images - self.annotated


# --- datasets ------------------------------------------------------------------


def list_datasets(root: Path) -> list[str]:
    """Return the names of the datasets under ``root``."""
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def create_dataset(root: Path, name: str, classes: list[str] | None = None) -> Path:
    """Create an empty dataset folder (with ``clase.txt``)."""
    name = name.strip().lower()
    if not NAME_PATTERN.fullmatch(name):
        raise DatasetError("l5.error.dataset_name")
    folder = root / name
    if folder.exists():
        raise DatasetError("l5.error.dataset_exists")
    folder.mkdir(parents=True)
    write_classes(folder, classes or [])
    return folder


def label_path(image: Path) -> Path:
    """Return the YOLO label file of an image."""
    return image.with_suffix(".txt")


def is_annotated(image: Path) -> bool:
    """Return whether the image has a label file (possibly empty)."""
    return label_path(image).exists()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _free_name(folder: Path, stem: str, suffix: str) -> Path:
    candidate = folder / f"{stem}{suffix}"
    number = 1
    while candidate.exists() or label_path(candidate).exists():
        candidate = folder / f"{stem}_{number}{suffix}"
        number += 1
    return candidate


def import_images(
    folder: Path, sources: list[Path], max_side: int | None = MAX_SIDE
) -> tuple[list[Path], int]:
    """Copy images into the dataset; return the new files and the skipped count.

    Files that are not images, cannot be read or have the same content as
    an image already in the dataset are skipped. A YOLO label file next to
    a source image is copied too (labels are relative, so resizing keeps
    them valid). With ``max_side`` larger photos are reduced, which keeps
    annotation and training fast on the Raspberry Pi. If the dataset has no
    classes yet and the images come with a ``clase.txt``, its classes are
    taken over, so annotated sets (for example the L4 demo) keep their names.
    """
    if not read_classes(folder):
        for source_dir in dict.fromkeys(s.parent for s in sources):
            if source_dir != folder and class_names(source_dir):
                write_classes(folder, class_names(source_dir))
                break
    known = {_digest(p) for p in list_images(folder)}
    added: list[Path] = []
    skipped = 0
    for source in sources:
        if source.suffix.lower() not in IMAGE_TYPES or not source.is_file():
            skipped += 1
            continue
        digest = _digest(source)
        image = cv2.imread(str(source))
        if digest in known or image is None:
            skipped += 1
            continue
        stem = re.sub(r"[^\w-]", "_", source.stem) or "img"
        target = _free_name(folder, stem, source.suffix.lower())
        height, width = image.shape[:2]
        if max_side and max(height, width) > max_side:
            scale = max_side / max(height, width)
            size = (round(width * scale), round(height * scale))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            target = target.with_suffix(".jpg")
            cv2.imwrite(str(target), image)
        else:
            shutil.copy2(source, target)
        if label_path(source).exists():
            shutil.copy2(label_path(source), label_path(target))
        known.add(digest)
        added.append(target)
    return added, skipped


def free_dataset_name(root: Path, base: str) -> str:
    """Return ``base`` or ``base_2``, ``base_3``… — the first unused name."""
    name, number = base, 1
    while (root / name).exists():
        number += 1
        name = f"{base}_{number}"
    return name


# --- classes --------------------------------------------------------------------


def read_classes(folder: Path) -> list[str]:
    """Return the class names of the dataset."""
    return class_names(folder)


def write_classes(folder: Path, classes: list[str]) -> None:
    """Store the class names in ``clase.txt``."""
    text = "".join(f"{name}\n" for name in classes)
    (folder / CLASSES_FILE).write_text(text, encoding="utf-8")


def _check_class_name(classes: list[str], name: str) -> str:
    name = name.strip()
    if not CLASS_PATTERN.fullmatch(name):
        raise DatasetError("l5.error.class_name")
    if name in classes:
        raise DatasetError("l5.error.class_exists")
    return name


def add_class(folder: Path, name: str) -> list[str]:
    """Append a class (its index is the next free one)."""
    classes = read_classes(folder)
    classes.append(_check_class_name(classes, name))
    write_classes(folder, classes)
    return classes


def rename_class(folder: Path, index: int, name: str) -> list[str]:
    """Rename a class; annotations keep their index, so they follow."""
    classes = read_classes(folder)
    others = classes[:index] + classes[index + 1 :]
    classes[index] = _check_class_name(others, name)
    write_classes(folder, classes)
    return classes


def remove_class(folder: Path, index: int) -> list[str]:
    """Remove an unused class; the indices of the following ones move down."""
    classes = read_classes(folder)
    if summarize(folder).boxes[index]:
        raise DatasetError("l5.error.class_used", name=classes[index])
    for image in list_images(folder):
        rows = read_rows(label_path(image))
        if rows:
            write_rows(
                label_path(image),
                [(c - 1 if c > index else c, cx, cy, w, h) for c, cx, cy, w, h in rows],
            )
    del classes[index]
    write_classes(folder, classes)
    return classes


# --- annotations ------------------------------------------------------------------

Row = tuple[int, float, float, float, float]  # class, cx, cy, w, h (relative)


def read_rows(path: Path) -> list[Row]:
    """Read the valid rows of a YOLO label file (missing file: no rows)."""
    if not path.exists():
        return []
    rows: list[Row] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            try:
                rows.append((int(parts[0]), *(float(x) for x in parts[1:])))  # type: ignore[arg-type]
            except ValueError:
                continue
    return rows


def write_rows(path: Path, rows: list[Row]) -> None:
    """Write a YOLO label file (an empty list writes an empty file)."""
    text = "".join(
        f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows
    )
    path.write_text(text, encoding="utf-8")


def summarize(folder: Path) -> Summary:
    """Count images, annotations and boxes per class; find invalid rows."""
    summary = Summary()
    n_classes = len(read_classes(folder))
    for image in list_images(folder):
        summary.images += 1
        path = label_path(image)
        if not path.exists():
            continue
        summary.annotated += 1
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [line for line in lines if line.strip()]
        if not rows:
            summary.background += 1
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parts = line.split()
            try:
                cls = int(parts[0])
                box = [float(x) for x in parts[1:]]
            except (ValueError, IndexError):
                cls, box = -1, []
            valid = (
                len(box) == 4
                and 0 <= cls < n_classes
                and box[2] > 0
                and box[3] > 0
                and all(-0.01 <= v <= 1.01 for v in box)
            )
            if valid:
                summary.boxes[cls] += 1
            else:
                summary.invalid.append(f"{path.name}:{number}")
    return summary


# --- split ------------------------------------------------------------------------


def make_split(
    folder: Path, val: float = 0.2, test: float = 0.0, seed: int = 0
) -> dict[str, int]:
    """Copy the annotated images into ``split/`` for YOLO training.

    Images without a label file are left out. The shuffle depends only on
    ``seed``, so the same dataset always gives the same split. Returns the
    number of images in each subset.
    """
    classes = read_classes(folder)
    if not classes:
        raise DatasetError("l5.error.no_classes")
    images = [p for p in list_images(folder) if is_annotated(p)]
    if len(images) < 2:
        raise DatasetError("l5.error.too_few")
    order = np.random.default_rng(seed).permutation(len(images))
    n_val = max(1, round(val * len(images)))
    n_test = round(test * len(images))
    if n_val + n_test >= len(images):
        raise DatasetError("l5.error.split_ratio")
    parts = {
        "val": order[:n_val],
        "test": order[n_val : n_val + n_test],
        "train": order[n_val + n_test :],
    }
    out = folder / SPLIT_DIR
    shutil.rmtree(out, ignore_errors=True)
    counts = {}
    for subset in SUBSETS:
        (out / "images" / subset).mkdir(parents=True)
        (out / "labels" / subset).mkdir(parents=True)
        for index in parts[subset]:
            image = images[index]
            shutil.copy2(image, out / "images" / subset / image.name)
            shutil.copy2(
                label_path(image), out / "labels" / subset / f"{image.stem}.txt"
            )
        counts[subset] = len(parts[subset])
    lines = [f"path: {out.resolve().as_posix()}", "train: images/train"]
    lines.append("val: images/val")
    if counts["test"]:
        lines.append("test: images/test")
    lines.append("names:")
    lines += [f"  {i}: {name}" for i, name in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def data_yaml(folder: Path) -> Path | None:
    """Return the ``data.yaml`` of the last split, if there is one."""
    path = folder / SPLIT_DIR / "data.yaml"
    return path if path.exists() else None
