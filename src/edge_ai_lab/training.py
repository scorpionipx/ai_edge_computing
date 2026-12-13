"""Train a YOLO model in a separate process and report the progress.

The L5 Train tab runs this module with ``python -m edge_ai_lab.training``
so that PyTorch never runs inside the GUI process: the window stays
responsive and *Stop* simply ends the process. After every epoch one line
``PROGRESS {json}`` is printed with the losses and validation metrics; at
the end ``DONE {json}`` gives the folder of the run and the best model.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROGRESS = "PROGRESS "
DONE = "DONE "
METRICS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "map50": "metrics/mAP50(B)",
    "map50_95": "metrics/mAP50-95(B)",
}


def epoch_report(trainer: Any) -> dict[str, Any]:
    """Collect the numbers of the epoch that just ended."""
    losses = trainer.label_loss_items(trainer.tloss, prefix="train")
    metrics = trainer.metrics or {}
    report: dict[str, Any] = {
        "epoch": trainer.epoch + 1,
        "epochs": trainer.epochs,
        "train_loss": round(float(sum(losses.values())), 4),
        "val_loss": round(
            float(sum(v for k, v in metrics.items() if k.startswith("val/"))), 4
        ),
    }
    for name, key in METRICS.items():
        report[name] = round(float(metrics.get(key, 0.0)), 4)
    return report


def emit(prefix: str, data: dict[str, Any]) -> None:
    """Print one machine-readable line."""
    print(prefix + json.dumps(data), flush=True)


def main(argv: list[str] | None = None) -> int:
    """Run the training described by the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="data.yaml")
    parser.add_argument("--model", type=Path, required=True, help="pretrained .pt")
    parser.add_argument("--out", type=Path, required=True, help="runs folder")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)
    if not args.model.is_file():
        print(f"Model not found: {args.model}", file=sys.stderr)
        return 2
    try:
        from ultralytics.models import YOLO
    except ImportError:
        print("Ultralytics is not installed: pip install ultralytics", file=sys.stderr)
        return 3

    model = YOLO(str(args.model))

    def on_epoch_end(trainer: Any) -> None:
        report = epoch_report(trainer)
        if report["epoch"] <= report["epochs"]:  # not the final validation
            emit(PROGRESS, report)

    model.add_callback("on_fit_epoch_end", on_epoch_end)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        device="cpu",
        project=str(args.out.resolve()),
        name=args.name,
        exist_ok=True,
        verbose=False,
    )
    trainer = model.trainer
    if trainer is None:  # train() always sets it
        return 1
    final = {name: epoch_report(trainer)[name] for name in METRICS}
    emit(
        DONE,
        {"save_dir": str(trainer.save_dir), "best": str(trainer.best), **final},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
