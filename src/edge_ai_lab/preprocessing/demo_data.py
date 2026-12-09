"""Demo data for L4: labelled signals and YOLO-annotated images.

The output is reproducible (same seed, same files) and identical to that of
the guide's ``emulator_date.py``, so the reference results in the guide hold:

- ``semnale.csv``: samples in the L2 export format, with the defects of a real
  acquisition (noise, 50 Hz hum, spikes, missing values, duplicate rows and
  a 1.5 s dropout);
- ``sesiuni.csv``: the labelled intervals;
- ``imagini/``: synthetic images (circles, squares, triangles), one YOLO
  label file per image and ``clase.txt``.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from edge_ai_lab.preprocessing.images import CLASSES_FILE, Image

SIGNALS_FILE = "semnale.csv"
LABELS_FILE = "sesiuni.csv"
IMAGES_DIR = "imagini"
DEFAULT_SEED = 42
DEFAULT_IMAGE_COUNT = 150

SOURCE = 1
ACCEL_CHANNEL, ACCEL_RATE, ACCEL_UNIT = 0, 200, "mm/s2"
TEMP_CHANNEL, TEMP_RATE, TEMP_UNIT = 1, 10, "mC"
SESSION_S = 20
SESSIONS = ("repaus", "mers", "alergare") * 4
DROPOUT_SESSION = 4
# label: ([(frequency [Hz], amplitude [mm/s2]), ...], noise [mm/s2])
ACTIVITY = {
    "repaus": ([], 60),
    "mers": ([(1.8, 2500), (3.6, 600)], 250),
    "alergare": ([(2.8, 6000), (5.6, 2000)], 500),
}
HEATING = {"repaus": -15, "mers": 10, "alergare": 40}  # mC/s
CLASSES = ("cerc", "patrat", "triunghi")
IMAGE_W, IMAGE_H = 640, 480

Row = tuple[float, int, int | str, str]


@dataclass(frozen=True)
class DemoSummary:
    """What :func:`generate` wrote."""

    folder: Path
    rows: int
    sessions: int
    images: int


def accel_signal(
    label: str, t: npt.NDArray[np.float64], rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Return the vertical acceleration for an activity: gravity + motion."""
    harmonics, noise = ACTIVITY[label]
    phase = rng.uniform(0, 2 * np.pi)
    x = np.full_like(t, 9810.0)
    for k, (freq, amplitude) in enumerate(harmonics, start=1):
        x += amplitude * np.sin(2 * np.pi * freq * t + k * phase)
    x += 300 * np.sin(2 * np.pi * 50 * t)  # mains hum picked up by the cable
    return x + rng.normal(0, noise, t.size)


def generate_signals(out: Path, rng: np.random.Generator) -> int:
    """Write the signal and label files; return the number of sample rows."""
    rows: list[Row] = []
    labels = []
    temperature = 24000.0
    for index, label in enumerate(SESSIONS):
        start = index * SESSION_S
        labels.append((start, start + SESSION_S, label))
        t = start + np.arange(SESSION_S * ACCEL_RATE) / ACCEL_RATE
        x = accel_signal(label, t, rng)
        spikes = rng.random(t.size) < 0.002
        x[spikes] += rng.choice([-1, 1], spikes.sum()) * 20000
        keep = np.ones(t.size, bool)
        if index == DROPOUT_SESSION:
            keep[2000:2300] = False
        for ti, xi, ok in zip(t, x, keep, strict=True):
            if ok:
                value: int | str = "" if rng.random() < 0.001 else round(float(xi))
                rows.append((round(float(ti), 4), ACCEL_CHANNEL, value, ACCEL_UNIT))
        for ti in start + np.arange(SESSION_S * TEMP_RATE) / TEMP_RATE:
            temperature += HEATING[label] / TEMP_RATE
            reading = int(temperature + rng.normal(0, 20))
            rows.append((round(float(ti), 4), TEMP_CHANNEL, reading, TEMP_UNIT))
    for i in rng.choice(len(rows), 25, replace=False):  # duplicate rows
        rows.append(rows[i])
    rows.sort(key=lambda row: (row[0], row[1]))
    with (out / SIGNALS_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timp_s", "sursa", "canal", "valoare", "unitate"])
        writer.writerows((t, SOURCE, ch, v, unit) for t, ch, v, unit in rows)
    with (out / LABELS_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_s", "stop_s", "eticheta"])
        writer.writerows(labels)
    return len(rows)


def _background(rng: np.random.Generator) -> Image:
    c1, c2 = rng.integers(40, 220, (2, 3))
    ramp = np.linspace(0, 1, IMAGE_W)[None, :, None]
    image = c1 + (c2 - c1) * ramp + rng.normal(0, 8, (IMAGE_H, IMAGE_W, 3))
    return np.asarray(np.clip(image, 0, 255), np.uint8)


Box = tuple[int, int, int, int]


def _draw(image: Image, cls: int, box: Box, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = box
    if cls == 0:
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        cv2.circle(image, center, (x2 - x1) // 2, color, -1, cv2.LINE_AA)
    elif cls == 1:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    else:
        points = np.array([((x1 + x2) // 2, y1), (x1, y2), (x2, y2)], np.int32)
        cv2.fillPoly(image, [points], color, cv2.LINE_AA)


def _overlaps(box: Box, boxes: list[Box]) -> bool:
    x1, y1, x2, y2 = box
    return any(
        x1 < b[2] + 10 and b[0] - 10 < x2 and y1 < b[3] + 10 and b[1] - 10 < y2
        for b in boxes
    )


def generate_image(rng: np.random.Generator) -> tuple[Image, list[tuple[int, Box]]]:
    """Return a synthetic image and its objects ``(class, pixel box)``."""
    image = _background(rng)
    objects: list[tuple[int, Box]] = []
    wanted = int(rng.integers(1, 5))
    for _ in range(100):  # placement attempts without overlap
        if len(objects) == wanted:
            break
        cls = int(rng.integers(len(CLASSES)))
        size = int(rng.integers(50, 170))
        x1 = int(rng.integers(0, IMAGE_W - size))
        y1 = int(rng.integers(0, IMAGE_H - size))
        box = (x1, y1, x1 + size, y1 + size)
        if not _overlaps(box, [b for _, b in objects]):
            r, g, b = (int(c) for c in rng.integers(0, 256, 3))
            _draw(image, cls, box, (r, g, b))
            objects.append((cls, box))
    gain = rng.uniform(0.35, 1.25)  # some images are underexposed
    image = np.clip(image * gain, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        image = np.asarray(cv2.GaussianBlur(image, (5, 5), 0), np.uint8)
    return image, objects


def generate_images(
    out: Path,
    count: int,
    rng: np.random.Generator,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Write ``count`` images with YOLO labels and ``clase.txt``."""
    folder = out / IMAGES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    (folder / CLASSES_FILE).write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    for index in range(count):
        image, objects = generate_image(rng)
        stem = f"img_{index:04d}"
        cv2.imwrite(str(folder / f"{stem}.jpg"), image)
        lines = []
        for cls, (x1, y1, x2, y2) in objects:
            cx, cy = (x1 + x2) / 2 / IMAGE_W, (y1 + y2) / 2 / IMAGE_H
            w, h = (x2 - x1) / IMAGE_W, (y2 - y1) / IMAGE_H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        label_text = "\n".join(lines) + "\n"
        (folder / f"{stem}.txt").write_text(label_text, encoding="utf-8")
        if progress is not None:
            progress(index + 1, count)


def generate(
    out: Path,
    seed: int = DEFAULT_SEED,
    image_count: int = DEFAULT_IMAGE_COUNT,
    progress: Callable[[int, int], None] | None = None,
) -> DemoSummary:
    """Write the complete demo data set into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = generate_signals(out, rng)
    generate_images(out, image_count, rng, progress)
    return DemoSummary(out, rows, len(SESSIONS), image_count)
