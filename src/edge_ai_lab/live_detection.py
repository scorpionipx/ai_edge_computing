"""YOLO detection with an ONNX model: preprocessing, ONNX Runtime, decoding.

Used by the L6 *Live detection* tab on frames from the USB camera or a video
file. It follows the chain of the L6 guide's ``detector.py`` (letterbox,
network, decoding, NMS) without Ultralytics. Class names and the input size
are read from the metadata Ultralytics stores in the exported ONNX file.
"""

import ast
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from edge_ai_lab.preprocessing.images import PAD_VALUE

Image = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass
class Detections:
    """Objects found in one image, in its pixel coordinates."""

    classes: IntArray
    scores: FloatArray
    boxes: FloatArray  # (N, 4): x1, y1, x2, y2

    def __len__(self) -> int:
        return len(self.classes)


@dataclass
class Timing:
    """Milliseconds spent in each stage of the last detection."""

    pre: float = 0.0
    inference: float = 0.0
    post: float = 0.0

    @property
    def total(self) -> float:
        """Return the time of the whole chain."""
        return self.pre + self.inference + self.post


def onnxruntime_available() -> bool:
    """Return whether ONNX Runtime is installed."""
    import importlib.util

    return importlib.util.find_spec("onnxruntime") is not None


def box_iou(a: FloatArray, b: FloatArray) -> FloatArray:
    """IoU of every box in ``a`` (N, 4) with every box in ``b`` (M, 4)."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.asarray(inter / np.maximum(union, 1e-9), np.float64)


def nms(
    boxes: FloatArray, scores: FloatArray, classes: IntArray, iou: float
) -> IntArray:
    """Keep the most confident box of each object (per class)."""
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        best, rest = int(order[0]), order[1:]
        keep.append(best)
        overlap = box_iou(boxes[best : best + 1], boxes[rest])[0]
        order = rest[(overlap < iou) | (classes[rest] != classes[best])]
    return np.array(keep, dtype=np.int64)


def letterbox(image: Image, size: int) -> tuple[Image, float, FloatArray]:
    """Resize into a ``size`` square keeping the aspect ratio, padded with grey.

    Returns the image, the scale and the offset ``(x, y, x, y)`` needed to
    map boxes back to the original image.
    """
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), PAD_VALUE, np.uint8)
    left, top = (size - new_w) // 2, (size - new_h) // 2
    out[top : top + new_h, left : left + new_w] = resized
    return out, scale, np.array([left, top, left, top], np.float64)


def decode(
    output: npt.NDArray[np.float32],
    conf: float,
    iou: float,
    scale: float,
    offset: FloatArray,
    shape: tuple[int, ...],
) -> Detections:
    """Turn the network output into detections in the original image.

    Two layouts are understood: ``(1, N, 6)`` from models that include NMS
    (YOLO26 by default) and the raw ``(1, 4 + classes, anchors)`` output.
    """
    if output.shape[-1] == 6:
        rows = output[0][output[0, :, 4] >= conf].astype(np.float64)
        boxes, scores = rows[:, :4], rows[:, 4]
        classes = rows[:, 5].astype(np.int64)
    else:
        pred = output[0].T.astype(np.float64)
        scores_all = pred[:, 4:]
        scores, classes = scores_all.max(axis=1), scores_all.argmax(axis=1)
        mask = scores >= conf
        cx, cy, w, h = pred[mask, :4].T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        scores, classes = scores[mask], classes[mask].astype(np.int64)
        keep = nms(boxes, scores, classes, iou)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
    boxes = (boxes - offset) / scale
    height, width = shape[:2]
    boxes = np.clip(boxes, 0, [width, height, width, height])
    return Detections(classes, scores, boxes)


@dataclass
class OnnxDetector:
    """An exported YOLO model run with ONNX Runtime on the CPU."""

    path: Path
    conf: float = 0.25
    iou: float = 0.7
    threads: int = 0  # 0: all cores
    names: list[str] = field(init=False)
    size: int = field(init=False)
    timing: Timing = field(init=False, default_factory=Timing)

    def __post_init__(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        self._session = ort.InferenceSession(
            str(self.path), options, providers=["CPUExecutionProvider"]
        )
        meta = self._session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta.get("names", "{}"))
        self.names = [str(names[k]) for k in sorted(names)]
        model_input = self._session.get_inputs()[0]
        self._input = model_input.name
        shape = model_input.shape
        self.size = int(shape[2]) if isinstance(shape[2], int) else 640

    def __call__(self, image: Image) -> Detections:
        """Detect the objects of a BGR image."""
        t0 = time.perf_counter()
        boxed, scale, offset = letterbox(image, self.size)
        rgb = boxed[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(rgb, np.float32)[None] / 255.0
        t1 = time.perf_counter()
        (output,) = self._session.run(None, {self._input: tensor})
        t2 = time.perf_counter()
        found = decode(
            np.asarray(output), self.conf, self.iou, scale, offset, image.shape
        )
        t3 = time.perf_counter()
        self.timing = Timing((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
        return found

    def class_name(self, index: int) -> str:
        """Return the name of a class index."""
        return self.names[index] if 0 <= index < len(self.names) else str(index)


def color(index: int) -> tuple[int, int, int]:
    """Return a distinct BGR colour for a class index."""
    hsv = np.array([[[(index * 67 // 2) % 180, 220, 230]]], np.uint8)
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw(image: Image, found: Detections, names: list[str]) -> Image:
    """Return a copy of the image with boxes, class names and scores."""
    out = image.copy()
    for cls, score, box in zip(found.classes, found.scores, found.boxes, strict=True):
        x1, y1, x2, y2 = (int(v) for v in box)
        bgr = color(int(cls))
        name = names[cls] if 0 <= cls < len(names) else str(cls)
        label = f"{name} {score:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 6, top + th + 6), bgr, -1)
        cv2.putText(
            out,
            label,
            (x1 + 3, top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def list_models(folder: Path) -> list[Path]:
    """Return the ONNX models of a folder, newest first."""
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.onnx"), key=lambda p: p.stat().st_mtime, reverse=True)
