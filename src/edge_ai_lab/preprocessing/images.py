"""Preprocessing and augmentation of annotated images; YOLO dataset export.

Boxes are handled internally as pixel corners ``(x1, y1, x2, y2)``; the YOLO
format (class, relative centre and size) is used only when reading and
writing label files.
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Config = dict[str, Any]

DEFAULT_CONFIG: Config = {
    "dimensiune": 640,  # side of the square output image (letterbox)
    "contrast_clahe": True,
    "filtru": "niciunul",  # niciunul, gaussian, median
    "nucleu": 3,
    "tonuri_gri": False,
    "impartire": [0.7, 0.2, 0.1],  # train, validation, test
    "augmentari_per_imagine": 2,  # training set only
    "rotatie_grade": 10,
    "scalare": 0.2,
    "translatie": 0.1,
    "oglindire": 0.5,
    "luminozitate": 0.3,
    "saturatie": 0.4,
    "zgomot": 8,
    "vizibil_minim": 0.4,  # smallest visible fraction of an object to keep it
}
FILTERS = ("niciunul", "gaussian", "median")
IMAGE_TYPES = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
CLASSES_FILE = "clase.txt"
SUBSETS = ("train", "val", "test")
PAD_VALUE = 114  # grey used by YOLO for letterbox padding


@dataclass
class Annotated:
    """An image with its objects: class ids and pixel corners."""

    image: Image
    classes: IntArray
    corners: FloatArray


def read_labels(path: Path) -> tuple[IntArray, FloatArray]:
    """Read a YOLO label file: ``class cx cy w h`` (relative, 0–1)."""
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return np.zeros(0, np.int64), np.zeros((0, 4))
    rows = np.loadtxt(path, ndmin=2)
    return rows[:, 0].astype(np.int64), rows[:, 1:].astype(np.float64)


def write_labels(path: Path, classes: IntArray, boxes: FloatArray) -> None:
    """Write a YOLO label file."""
    lines = [
        f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n"
        for c, (cx, cy, w, h) in zip(classes, boxes, strict=True)
    ]
    path.write_text("".join(lines), encoding="utf-8")


def to_corners(boxes: FloatArray, width: int, height: int) -> FloatArray:
    """Convert relative YOLO boxes ``(cx, cy, w, h)`` to pixel corners."""
    cx, cy, w, h = boxes.T
    return np.stack(
        [
            (cx - w / 2) * width,
            (cy - h / 2) * height,
            (cx + w / 2) * width,
            (cy + h / 2) * height,
        ],
        axis=1,
    )


def to_yolo(corners: FloatArray, width: int, height: int) -> FloatArray:
    """Convert pixel corners to relative YOLO boxes ``(cx, cy, w, h)``."""
    x1, y1, x2, y2 = corners.T
    return np.stack(
        [
            (x1 + x2) / 2 / width,
            (y1 + y2) / 2 / height,
            (x2 - x1) / width,
            (y2 - y1) / height,
        ],
        axis=1,
    )


def load(path: Path) -> Annotated:
    """Read an image and the YOLO labels stored next to it, if any."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"{path} is not a valid image")
    classes, boxes = read_labels(path.with_suffix(".txt"))
    height, width = image.shape[:2]
    return Annotated(
        np.asarray(image, np.uint8), classes, to_corners(boxes, width, height)
    )


def list_images(folder: Path) -> list[Path]:
    """Return the images of ``folder``, sorted by name."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)


def class_names(folder: Path) -> list[str]:
    """Return the class names from ``clase.txt``, or an empty list."""
    path = folder / CLASSES_FILE
    return path.read_text(encoding="utf-8").split() if path.exists() else []


# --- preprocessing (every image) ---------------------------------------------


def letterbox(item: Annotated, size: int) -> Annotated:
    """Resize to a ``size`` square, keeping the aspect ratio; pad with grey."""
    height, width = item.image.shape[:2]
    scale = size / max(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    resized = cv2.resize(item.image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    corners = item.corners * scale + np.array([left, top, left, top])
    return Annotated(canvas, item.classes, corners)


def clahe(image: Image) -> Image:
    """Apply adaptive histogram equalisation to the luminance (L of Lab)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return np.asarray(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), np.uint8)


def preprocess(item: Annotated, config: Config) -> Annotated:
    """Contrast, filtering, colour conversion and letterbox, as configured."""
    image = item.image
    if config["contrast_clahe"]:
        image = clahe(image)
    k = int(config["nucleu"]) | 1
    if config["filtru"] == "gaussian":
        image = np.asarray(cv2.GaussianBlur(image, (k, k), 0), np.uint8)
    elif config["filtru"] == "median":
        image = np.asarray(cv2.medianBlur(image, k), np.uint8)
    if config["tonuri_gri"]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), np.uint8)
    return letterbox(Annotated(image, item.classes, item.corners), config["dimensiune"])


def to_tensor(image: Image) -> npt.NDArray[np.float32]:
    """Convert BGR uint8 ``(H, W, 3)`` to RGB float32 ``(3, H, W)`` in [0, 1]."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.asarray(rgb.transpose(2, 0, 1), np.float32) / np.float32(255)


# --- augmentation (training set only) ----------------------------------------


def _area(boxes: FloatArray) -> FloatArray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def random_affine(
    item: Annotated, config: Config, rng: np.random.Generator
) -> Annotated:
    """Rotate, scale, shift and mirror; the boxes follow the image.

    The four corners of every box go through the same transform and the new
    box is the smallest one containing them. Objects left mostly outside the
    image are dropped.
    """
    height, width = item.image.shape[:2]
    angle = rng.uniform(-1, 1) * config["rotatie_grade"]
    scale = 1 + rng.uniform(-1, 1) * config["scalare"]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[:, 2] += rng.uniform(-1, 1, 2) * config["translatie"] * [width, height]
    if rng.random() < config["oglindire"]:
        matrix[0] = -matrix[0]
        matrix[0, 2] += width
    border = (PAD_VALUE, PAD_VALUE, PAD_VALUE)
    image = cv2.warpAffine(item.image, matrix, (width, height), borderValue=border)

    x1, y1, x2, y2 = item.corners.T
    points = np.stack([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], axis=0)
    points = np.einsum("ij,kjn->kin", matrix[:, :2], points) + matrix[:, 2, None]
    moved = np.stack(
        [
            points[:, 0].min(0),
            points[:, 1].min(0),
            points[:, 0].max(0),
            points[:, 1].max(0),
        ],
        axis=1,
    )
    clipped = moved.clip(0, [width, height, width, height])
    keep = _area(clipped) >= config["vizibil_minim"] * _area(moved)
    return Annotated(np.asarray(image, np.uint8), item.classes[keep], clipped[keep])


def random_photometric(image: Image, config: Config, rng: np.random.Generator) -> Image:
    """Change brightness, saturation and noise; object positions stay."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= 1 + rng.uniform(-1, 1) * config["saturatie"]
    hsv[..., 2] *= 1 + rng.uniform(-1, 1) * config["luminozitate"]
    bgr = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    noise = rng.normal(0, config["zgomot"], bgr.shape)
    return np.asarray((bgr + noise).clip(0, 255), np.uint8)


def augment(item: Annotated, config: Config, rng: np.random.Generator) -> Annotated:
    """Apply a random geometric and then a random photometric transform."""
    moved = random_affine(item, config, rng)
    image = random_photometric(moved.image, config, rng)
    return Annotated(image, moved.classes, moved.corners)


# --- dataset -----------------------------------------------------------------


def split(
    paths: list[Path], ratios: list[float], rng: np.random.Generator
) -> dict[str, list[Path]]:
    """Shuffle and split the images; this happens BEFORE augmentation."""
    order = rng.permutation(len(paths))
    n_train = round(ratios[0] * len(paths))
    n_val = round(ratios[1] * len(paths))
    parts = np.split(order, [n_train, n_train + n_val])
    return {
        name: [paths[i] for i in part]
        for name, part in zip(SUBSETS, parts, strict=True)
    }


def _save(out: Path, subset: str, stem: str, item: Annotated) -> None:
    height, width = item.image.shape[:2]
    cv2.imwrite(str(out / "images" / subset / f"{stem}.jpg"), item.image)
    boxes = to_yolo(item.corners, width, height)
    write_labels(out / "labels" / subset / f"{stem}.txt", item.classes, boxes)


def export_yolo(
    source: Path,
    out: Path,
    config: Config,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, int]:
    """Create a YOLO dataset (``images/``, ``labels/``, ``data.yaml``).

    Every image is preprocessed; training images also get
    ``augmentari_per_imagine`` augmented copies. Returns the number of
    images in each subset.
    """
    rng = np.random.default_rng(seed)
    shutil.rmtree(out, ignore_errors=True)
    paths = list_images(source)
    parts = split(paths, config["impartire"], rng)
    counts = {}
    done = 0
    for subset, subset_paths in parts.items():
        (out / "images" / subset).mkdir(parents=True)
        (out / "labels" / subset).mkdir(parents=True)
        for path in subset_paths:
            item = preprocess(load(path), config)
            _save(out, subset, path.stem, item)
            if subset == "train":
                for k in range(config["augmentari_per_imagine"]):
                    _save(
                        out, subset, f"{path.stem}_aug{k}", augment(item, config, rng)
                    )
            done += 1
            if progress is not None:
                progress(done, len(paths))
        counts[subset] = len(list((out / "images" / subset).iterdir()))
    lines = [f"path: {out.resolve().as_posix()}", "train: images/train"]
    lines += ["val: images/val", "test: images/test", "names:"]
    lines += [f"  {i}: {name}" for i, name in enumerate(class_names(source))]
    (out / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def load_config(path: Path) -> Config:
    """Return the defaults updated with the ``imagini`` section of a file."""
    config = dict(DEFAULT_CONFIG)
    with path.open(encoding="utf-8") as handle:
        config.update(json.load(handle).get("imagini", {}))
    return config
