"""The L4 page: guide and viewer tabs, demo data, signal and image tools."""

import functools
import json

import numpy as np
import pytest
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication

from edge_ai_lab.gui.l4_viewer import PreprocessingViewer
from edge_ai_lab.gui.pages import LabPage
from edge_ai_lab.gui.theme import Theme
from edge_ai_lab.i18n import Translator
from edge_ai_lab.labs import LABS
from edge_ai_lab.preprocessing import demo_data, images, signals

IMAGE_COUNT = 6


def finish(task):
    """Wait for a background task and deliver its queued signals."""
    assert task is not None
    assert task.wait(60_000)
    for _ in range(5):
        QApplication.processEvents()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("l4")
    demo_data.generate(folder, image_count=IMAGE_COUNT)
    return folder


@pytest.fixture
def translator():
    return Translator("ro")


@pytest.fixture
def viewer(qapp, translator, theme_manager, data_dir):
    widget = PreprocessingViewer(translator, theme_manager, data_dir)
    widget.resize(1200, 800)
    return widget


def lab(lab_id):
    return next(info for info in LABS if info.lab_id == lab_id)


def test_l4_page_has_guide_and_viewer_tabs(qapp, translator):
    page = LabPage(lab("L4"), translator)
    assert page.tabs is not None
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == [
        "Ghid",
        "Vizualizator",
        "Progres",
    ]
    assert page.guide_view is page.tabs.widget(0)

    translator.set_language("en")
    assert page.tabs.tabText(1) == "Viewer"


def test_viewer_is_built_only_when_opened(qapp, translator):
    page = LabPage(lab("L4"), translator)
    tab = page.tool_tabs[0]
    assert tab.widget is None
    page.show()
    page.tabs.setCurrentIndex(1)
    QApplication.processEvents()
    assert isinstance(tab.widget, PreprocessingViewer)
    page.close()


def test_other_labs_have_guide_and_progress_tabs(qapp, translator):
    page = LabPage(lab("L1"), translator)
    assert [page.tabs.tabText(i) for i in range(page.tabs.count())] == [
        "Ghid",
        "Progres",
    ]


def test_empty_folder_invites_to_generate(qapp, translator, tmp_path, monkeypatch):
    viewer = PreprocessingViewer(translator, data_dir=tmp_path / "new")
    assert not viewer.has_data()
    assert "Generează date demo" in viewer.status.text()
    assert viewer.signal_tool.result is None

    small = functools.partial(demo_data.generate, image_count=IMAGE_COUNT)
    monkeypatch.setattr(demo_data, "generate", small)
    finish(viewer.generate())
    assert viewer.has_data()
    assert "50125" in viewer.status.text()
    assert viewer.signal_tool.result is not None
    assert len(viewer.image_tool.paths) == IMAGE_COUNT
    assert viewer.generate_button.isEnabled()


def test_signal_tool_shows_reference_results(viewer):
    tool = viewer.signal_tool
    assert tool.result is not None
    assert len(tool.result.table) == 225
    assert "Impulsuri corectate: 89" in tool.report.text()
    assert len(tool.figure.axes) == 4
    assert tool.export_button.isEnabled()


def test_signal_tool_warns_about_filters_above_nyquist(viewer):
    tool = viewer.signal_tool
    tool.channel.setCurrentIndex(1)  # temperature, 10 Hz
    tool.update_view()
    assert "Filtre ignorate" in tool.report.text()
    assert tool.result.report.rate_hz == 10


def test_parameter_changes_recompute_after_a_delay(viewer):
    tool = viewer.signal_tool
    tool.window_length.setValue(4.0)
    assert tool._timer.isActive()
    tool.update_view()  # what the timer would do
    assert len(tool.result.table) < 225


def test_signal_config_round_trip(viewer):
    tool = viewer.signal_tool
    tool.notch.setChecked(False)
    tool.highpass.setValue(0.5)
    tool.median.setValue(5)
    tool.normalization.setCurrentIndex(1)
    config = tool.config()
    assert [f["tip"] for f in config["filtre"]] == ["trece_sus", "trece_jos", "median"]
    assert config["normalizare"] == "minmax"

    tool.set_config(signals.DEFAULT_CONFIG)
    assert tool.notch.isChecked() and tool.highpass.value() == 0
    tool.set_config(config)
    assert tool.config() == config


def test_image_tool_previews_preprocessing_and_augmentation(viewer):
    tool = viewer.image_tool
    assert tool.files.count() == IMAGE_COUNT
    assert tool.processed.image.shape == (640, 640, 3)
    assert tool.before.pixmap() is not None and not tool.before.pixmap().isNull()

    tool.augment.setChecked(True)
    first = tool.processed.corners.copy()
    tool.next_variant()
    assert tool.seed == 1
    assert not (
        first.shape == tool.processed.corners.shape
        and (first == tool.processed.corners).all()
    )

    tool.image_size.setValue(320)
    assert tool.processed.image.shape == (320, 320, 3)


def test_image_config_round_trip(viewer):
    tool = viewer.image_tool
    tool.filter.setCurrentIndex(2)
    tool.gray.setChecked(True)
    config = tool.config()
    assert config["filtru"] == "median" and config["tonuri_gri"]
    tool.set_config(images.DEFAULT_CONFIG)
    assert tool.config()["filtru"] == "niciunul"
    tool.set_config(config)
    assert tool.config() == config


def test_yolo_export_runs_in_background(viewer, tmp_path):
    out = tmp_path / "set_yolo"
    finish(viewer.image_tool.export(out))
    assert (out / "data.yaml").exists()
    assert "train: 12" in viewer.image_tool.info.text()  # 4 images x 3
    assert viewer.image_tool.export_button.isEnabled()


def test_saved_configuration_works_with_the_guide_scripts(viewer, tmp_path):
    viewer.signal_tool.lowpass.setValue(8)
    path = tmp_path / "config_l4.json"
    viewer.save_config(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"semnale", "imagini"}
    assert signals.load_config(path) == viewer.signal_tool.config()
    assert images.load_config(path) == viewer.image_tool.config()

    viewer.signal_tool.lowpass.setValue(15)
    viewer.load_config(path)
    assert viewer.signal_tool.lowpass.value() == 8


def test_broken_configuration_is_reported(viewer, tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    viewer.load_config(path)
    assert viewer.status.text().startswith("Eroare")


def test_viewer_follows_language(viewer, translator):
    translator.set_language("en")
    assert viewer.generate_button.text() == "Generate demo data"
    assert viewer.tabs.tabText(0) == "Signals"
    assert viewer.signal_tool.figure.axes[0].get_title() == "Raw signal"
    assert viewer.image_tool.filter.itemText(0) == "None"


def test_plots_follow_theme(viewer, theme_manager):
    theme_manager.set_theme(Theme.DARK)
    window = QApplication.palette().color(QPalette.ColorRole.Window)
    face = viewer.signal_tool.figure.get_facecolor()
    assert abs(face[0] * 255 - window.red()) < 2
    assert window.lightness() < 128


def test_demo_images_are_saved_as_an_l5_dataset(viewer, tmp_path):
    from edge_ai_lab import datasets
    from edge_ai_lab.gui.l5_tools import L5Workbench

    root = tmp_path / "L5" / datasets.DATASETS_DIR
    viewer.datasets_root = root
    assert viewer.annotated_images() == IMAGE_COUNT
    assert datasets.free_dataset_name(root, "demo_l4") == "demo_l4"
    workbench = L5Workbench(viewer._translator, tmp_path / "L5", tmp_path / "m")
    workbench.show()
    assert workbench.bar.folder is None

    finish(viewer.save_l5_dataset("demo_l4"))
    folder = root / "demo_l4"
    assert datasets.read_classes(folder) == list(demo_data.CLASSES)
    summary = datasets.summarize(folder)
    assert summary.images == IMAGE_COUNT
    assert summary.annotated == IMAGE_COUNT
    assert not summary.invalid
    assert "„demo_l4”" in viewer.status.text()
    assert viewer.to_l5_button.isEnabled()

    # L5 picks the new dataset up when it is shown again
    workbench.hide()
    workbench.show()
    assert workbench.bar.folder == folder

    assert datasets.free_dataset_name(root, "demo_l4") == "demo_l4_2"
    with pytest.raises(datasets.DatasetError):
        viewer.save_l5_dataset("demo_l4")
    with pytest.raises(datasets.DatasetError):
        viewer.save_l5_dataset("Nume Invalid")


def test_saving_without_annotated_images_explains_why(
    qapp, translator, tmp_path, monkeypatch
):
    from PyQt6.QtWidgets import QMessageBox

    viewer = PreprocessingViewer(
        translator, data_dir=tmp_path / "gol", datasets_root=tmp_path / "seturi"
    )
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: shown.append(args[2]))
    viewer.to_l5_button.click()
    assert shown and "nu are imagini adnotate" in shown[0]
    assert not (tmp_path / "seturi").exists()


def test_live_mode_streams_and_processes_the_signal(viewer):
    tool = viewer.signal_tool
    assert tool.live_button.isEnabled() and not tool.live
    tool.live_button.click()
    assert tool.live and tool.live_button.text() == "■ Oprește fluxul"
    assert not tool.export_button.isVisible()
    assert not tool.open_button.isEnabled()
    for _ in range(40):  # 20 s of stream
        tool.advance(0.5)
    stats = tool.processor.stats
    assert stats.received > 3000 and stats.windows > 10
    assert "Flux: 200 Hz, bucla 1" in tool.report.text()
    assert len(tool.figure.axes) == 4
    assert len(tool.raw_line.get_xdata()) > 0

    # a parameter change applies at once, the stream goes on
    clock = tool.clock
    tool.lowpass.setValue(8)
    tool.update_view()
    assert tool.live and tool.clock == clock
    assert tool.processor.config["filtre"][-1]["frecventa"] == 8
    assert tool.processor.stats.received == 0
    tool.advance(1)
    assert tool.processor.stats.received > 0

    tool.live_button.click()
    assert not tool.live and tool.result is not None  # offline view is back
    assert tool.open_button.isEnabled()


def test_live_mode_stops_when_the_tab_is_hidden(viewer):
    viewer.show()
    viewer.tabs.setCurrentIndex(0)
    tool = viewer.signal_tool
    tool.set_live(True)
    assert tool._live_timer.isActive()
    viewer.tabs.setCurrentIndex(1)
    assert not tool.live and not tool._live_timer.isActive()
    viewer.hide()


def test_signals_open_any_numeric_csv(qapp, translator, tmp_path):
    from edge_ai_lab.gui.l4_viewer import SignalTool

    rate = 50
    t = np.arange(0, 30, 1 / rate)
    lines = ["ax;ay"] + [f"{np.sin(v):.4f};{np.cos(v):.4f}" for v in t]
    path = tmp_path / "jurnal.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tool = SignalTool(translator)
    assert not tool.live_button.isEnabled()
    tool.csv_rate.setValue(rate)
    tool.load(path)
    assert tool.channel.count() == 2 and "ay" in tool.channel.itemText(1)
    assert tool.result is not None and tool.result.report.rate_hz == rate
    tool.set_live(True)
    tool.advance(5)
    assert (
        tool.stream.rate == rate and tool.processor.stats.received == 5 * rate + 1
    )  # t = 0 … 5 s
    tool.channel.setCurrentIndex(1)
    tool.update_view()
    assert tool.clock == 0 and tool.processor.config["canal"] == 1
    tool.set_live(False)

    bad = tmp_path / "text.csv"
    bad.write_text("nume\nana\n", encoding="utf-8")
    tool.load(bad)
    assert tool.recording is None and "Eroare" in tool.report.text()
    assert not tool.live_button.isEnabled()
