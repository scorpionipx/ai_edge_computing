"""Export of L5 models for L6 and live detection on a camera or video file."""

import json
import os
import sys
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from edge_ai_lab import live_detection, model_export
from edge_ai_lab.gui.l5_tools import ExportTab, best_map, list_runs, run_setting
from edge_ai_lab.gui.lab_tools import tools_for
from edge_ai_lab.i18n import Translator

SIZE = 64  # input side of the test model


def tiny_model(path, rows, names=("cana", "cheie")):
    """Write an ONNX model whose output is always ``rows`` (YOLO26 layout)."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    output = np.zeros((1, 300, 6), np.float32)
    if rows:
        output[0, : len(rows)] = rows
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["output0"],
                value=numpy_helper.from_array(output, "value"),
            )
        ],
        "tiny",
        [
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, SIZE, SIZE]
            )
        ],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 300, 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    names_text = str(dict(enumerate(names)))
    for key, value in (("names", names_text), ("imgsz", f"[{SIZE}, {SIZE}]")):
        entry = model.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.save(model, str(path))
    return path


def write_video(path, frames=8, size=(128, 64)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, size)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 40 + 10 * i, np.uint8)
        writer.write(frame)
    writer.release()
    return path


# --- detection core --------------------------------------------------------------


def test_letterbox_scales_and_centres():
    image = np.zeros((50, 100, 3), np.uint8)
    boxed, scale, offset = live_detection.letterbox(image, 64)
    assert boxed.shape == (64, 64, 3)
    assert scale == pytest.approx(0.64)
    assert list(offset) == [0, 16, 0, 16]
    assert boxed[0, 0, 0] == 114  # grey padding


def test_decode_end_to_end_output_maps_back_to_the_image():
    output = np.zeros((1, 300, 6), np.float32)
    output[0, 0] = [0, 16, 32, 48, 0.9, 1]
    output[0, 1] = [10, 20, 30, 40, 0.1, 0]  # below the threshold
    found = live_detection.decode(
        output, 0.25, 0.7, 0.64, np.array([0, 16, 0, 16.0]), (50, 100, 3)
    )
    assert len(found) == 1 and found.classes[0] == 1
    assert found.boxes[0] == pytest.approx([0, 0, 50, 50])


def test_decode_raw_output_applies_nms():
    # 3 anchors, 2 classes: two overlapping boxes of class 0 and one of class 1
    pred = np.array(
        [
            [20, 10, 21, 0.9, 0.0],
            [20, 10, 21, 0.8, 0.0],
            [60, 60, 61, 0.0, 0.7],
        ],
        np.float32,
    )
    xywh_scores = np.zeros((1, 6, 3), np.float32)
    xywh_scores[0, 0] = pred[:, 0]  # cx
    xywh_scores[0, 1] = pred[:, 0]  # cy
    xywh_scores[0, 2] = pred[:, 1]  # w
    xywh_scores[0, 3] = pred[:, 1]  # h
    xywh_scores[0, 4] = pred[:, 3]
    xywh_scores[0, 5] = pred[:, 4]
    found = live_detection.decode(
        xywh_scores, 0.25, 0.7, 1.0, np.zeros(4), (100, 100, 3)
    )
    assert sorted(found.classes.tolist()) == [0, 1]
    assert max(found.scores) == pytest.approx(0.9)


def test_onnx_detector_reads_names_and_size(tmp_path):
    pytest.importorskip("onnxruntime")
    path = tiny_model(tmp_path / "m.onnx", [[16, 16, 48, 48, 0.8, 0]])
    detector = live_detection.OnnxDetector(path)
    assert detector.names == ["cana", "cheie"]
    assert detector.size == SIZE
    found = detector(np.zeros((128, 128, 3), np.uint8))
    assert found.boxes[0] == pytest.approx([32, 32, 96, 96])
    assert detector.timing.total > 0
    drawn = live_detection.draw(
        np.zeros((128, 128, 3), np.uint8), found, detector.names
    )
    assert drawn.any()


def test_models_are_listed_newest_first(tmp_path):
    old = tmp_path / "a.onnx"
    new = tmp_path / "b.onnx"
    old.write_bytes(b"x")
    new.write_bytes(b"x")
    os.utime(old, (time.time() - 100, time.time() - 100))
    (tmp_path / "a.pt").write_bytes(b"x")
    assert live_detection.list_models(tmp_path) == [new, old]
    assert live_detection.list_models(tmp_path / "none") == []


# --- export ---------------------------------------------------------------------


def test_export_script_checks_its_inputs(tmp_path):
    out = ["--out", str(tmp_path), "--name", "m"]
    assert model_export.main(["--model", str(tmp_path / "x.pt"), *out]) == 2
    (tmp_path / "best.pt").write_bytes(b"x")
    assert (
        model_export.main(["--model", str(tmp_path / "best.pt"), *out, "--int8"]) == 2
    )


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "L5" / "runs"
    for name, imgsz, maps in (("vechi", 320, [0.4, 0.5]), ("cani_yolo26n", 160, [0.7])):
        run = root / name
        (run / "weights").mkdir(parents=True)
        (run / "weights" / "best.pt").write_bytes(b"x")
        (run / "args.yaml").write_text(
            f"model: yolo26n.pt\ndata: {tmp_path / 'data.yaml'}\nimgsz: {imgsz}\n",
            encoding="utf-8",
        )
        rows = "".join(f"{i + 1},1.0,{m}\n" for i, m in enumerate(maps))
        (run / "results.csv").write_text(
            "epoch,time,metrics/mAP50-95(B)\n" + rows, encoding="utf-8"
        )
        time.sleep(0.02)
    (root / "neterminat" / "weights").mkdir(parents=True)  # no best.pt
    return root


def test_runs_are_found_with_their_settings(runs):
    found = list_runs(runs)
    assert [r.name for r in found] == ["cani_yolo26n", "vechi"]
    assert run_setting(found[0], "imgsz") == "160"
    assert run_setting(found[0], "lipsa") is None
    assert best_map(found[1]) == pytest.approx(0.5)


@pytest.fixture
def export_tab(qapp, runs, tmp_path):
    tab = ExportTab(Translator("ro"), runs, tmp_path / "L6" / "modele")
    tab.retranslate()
    yield tab
    tab.close()


def test_export_tab_lists_runs_and_builds_the_command(export_tab, tmp_path):
    assert export_tab.runs.count() == 2
    assert "cani_yolo26n" in export_tab.runs.item(0).text()
    assert "0.700" in export_tab.runs.item(0).text()
    command = export_tab.command()
    assert command[0].endswith("model_export.py")
    assert command[command.index("--imgsz") + 1] == "160"
    assert command[command.index("--name") + 1] == "cani_yolo26n"
    assert "--int8" not in command
    export_tab.int8.setChecked(True)
    command = export_tab.command()
    assert command[command.index("--data") + 1] == str(tmp_path / "data.yaml")
    assert str(tmp_path / "L6" / "modele") in export_tab.destination.text()


def test_export_runs_in_a_process_and_reports_the_files(
    export_tab, tmp_path, monkeypatch
):
    out = tmp_path / "L6" / "modele"
    files = [str(out / "cani_yolo26n.pt"), str(out / "cani_yolo26n.onnx")]
    script = tmp_path / "fake_export.py"
    script.write_text(
        "print('exporting')\n"
        f"print({model_export.DONE + json.dumps({'files': files})!r})\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(export_tab, "command", lambda: [str(script)])
    received = []
    export_tab.exported.connect(received.append)
    loop = QEventLoop()
    export_tab.export(sys.executable)
    assert not export_tab.export_button.isEnabled()
    export_tab.process.finished.connect(lambda *_: QTimer.singleShot(0, loop.quit))
    QTimer.singleShot(30_000, loop.quit)
    loop.exec()
    assert "cani_yolo26n.onnx" in export_tab.status.text()
    assert "Detecție live" in export_tab.status.text()
    assert "exporting" in export_tab.log.toPlainText()
    assert [str(f) for f in received[0]] == files
    assert export_tab.export_button.isEnabled()


# --- live detection tab ---------------------------------------------------------------


def test_l6_has_the_live_detection_tool():
    assert [tool.title_key for tool in tools_for("L6")] == ["l6.tab.live"]


@pytest.fixture
def live(qapp, tmp_path):
    from edge_ai_lab.gui.l6_live import LiveDetectionTool

    tool = LiveDetectionTool(Translator("ro"), tmp_path / "L6" / "modele")
    yield tool
    tool.stop()
    tool.close()


def test_without_models_the_student_is_sent_to_l5(live, tmp_path):
    assert live.model.count() == 0
    assert not live.start_button.isEnabled()
    shown = live.message.text().replace(chr(0x200B), "")  # break points
    assert str(tmp_path / "L6" / "modele") in shown
    assert live.source.itemData(0) == 0  # the first USB camera by default


def test_live_detection_on_a_video_file(live, tmp_path):
    pytest.importorskip("onnxruntime")
    models = tmp_path / "L6" / "modele"
    models.mkdir(parents=True)
    tiny_model(models / "cani.onnx", [[16, 16, 48, 48, 0.8, 0], [0, 0, 8, 8, 0.6, 1]])
    live.refresh_models()
    assert live.model.currentText() == "cani.onnx"
    assert "Alegeți modelul și camera" in live.message.text()  # notice replaced
    live.set_video_file(write_video(tmp_path / "v.avi"))
    assert live.selected_source() == str(tmp_path / "v.avi")
    live.start()
    assert live.running and not live.start_button.isEnabled()
    assert "cana, cheie" in live.message.text()
    deadline = time.time() + 20
    while "Obiecte: 2" not in live.stats.text() and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert "Obiecte: 2" in live.stats.text()
    assert "cana x1" in live.stats.text()
    assert live.video.frame is not None
    live.conf.setValue(0.7)  # applied to the running detector
    assert live.detector.conf == pytest.approx(0.7)
    live.stop()
    assert not live.running and live.start_button.isEnabled()


def test_a_missing_camera_is_reported(live, tmp_path):
    pytest.importorskip("onnxruntime")
    models = tmp_path / "L6" / "modele"
    models.mkdir(parents=True)
    tiny_model(models / "m.onnx", [])
    live.refresh_models()
    live.set_video_file(tmp_path / "nu_exista.avi")
    live.start()
    live.worker.wait(10_000)
    QApplication.processEvents()
    assert "nu se poate deschide" in live.message.text()


def test_broken_model_file_is_reported(live, tmp_path):
    pytest.importorskip("onnxruntime")
    models = tmp_path / "L6" / "modele"
    models.mkdir(parents=True)
    (models / "stricat.onnx").write_bytes(b"not a model")
    live.refresh_models()
    live.set_video_file(write_video(tmp_path / "v.avi"))
    live.start()
    assert not live.running
    assert "nu se poate încărca" in live.message.text()
