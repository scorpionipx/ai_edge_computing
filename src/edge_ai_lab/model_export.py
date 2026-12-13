"""Export a model trained in L5 to ONNX for the L6 detectors.

The L5 Train tab runs this file with the application's Python (like
``training.py``), so Ultralytics never runs inside the GUI process. The
model is copied as ``<name>.pt`` into the output folder (``$LUCRU/L6/modele``)
and exported next to it as ``<name>.onnx`` (and ``<name>_int8.onnx`` on
request). ``<name>.json`` records the preprocessing used in training – the
L5 datasets are not preprocessed (no CLAHE) – in the ``imagini`` section
read by the L6 scripts' ``--config`` option. The last line printed is
``DONE {json}`` with the files created.
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

DONE = "DONE "
# Preprocessing of images that were not preprocessed in L4: letterbox only.
PLAIN_PREPROCESSING = {
    "contrast_clahe": False,
    "filtru": "niciunul",
    "tonuri_gri": False,
}


def main(argv: list[str] | None = None) -> int:
    """Run the export described by the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", type=Path, required=True, help="best.pt from L5")
    parser.add_argument("--out", type=Path, required=True, help="L6 models folder")
    parser.add_argument("--name", required=True, help="file name without extension")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--int8", action="store_true", help="also an INT8 model")
    parser.add_argument("--data", type=Path, help="data.yaml, for INT8 calibration")
    args = parser.parse_args(argv)
    if not args.model.is_file():
        print(f"Model not found: {args.model}", file=sys.stderr)
        return 2
    if args.int8 and (args.data is None or not args.data.is_file()):
        print("INT8 needs the dataset's data.yaml (--data)", file=sys.stderr)
        return 2
    try:
        from ultralytics.models import YOLO
    except ImportError:
        print("Ultralytics is not installed: pip install ultralytics", file=sys.stderr)
        return 3
    logging.getLogger("ultralytics").setLevel(logging.WARNING)

    args.out.mkdir(parents=True, exist_ok=True)
    source = args.out / f"{args.name}.pt"
    shutil.copy2(args.model, source)
    files = [source]
    if args.int8:
        # INT8 first: quantising removes an intermediate <name>.onnx (FP32)
        path = Path(
            YOLO(str(source)).export(
                format="onnx", imgsz=args.imgsz, quantize=8, data=str(args.data)
            )
        )
        files.append(path)
    path = Path(YOLO(str(source)).export(format="onnx", imgsz=args.imgsz))
    files.insert(1, path)
    config = args.out / f"{args.name}.json"
    config.write_text(
        json.dumps({"imagini": {**PLAIN_PREPROCESSING, "dimensiune": args.imgsz}})
        + "\n",
        encoding="utf-8",
    )
    files.append(config)
    for file in files:
        print(f"{file}: {file.stat().st_size / 1e6:.1f} MB")
    print(DONE + json.dumps({"files": [str(f) for f in files]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
