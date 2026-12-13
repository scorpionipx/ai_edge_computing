"""L5: students' own datasets, annotation, split, model choice and training."""

import json
import sys

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QEventLoop, QPoint, QPointF, Qt, QTimer
from PyQt6.QtTest import QTest

from edge_ai_lab import datasets, training, yolo_models
from edge_ai_lab.gui.annotation_canvas import Box
from edge_ai_lab.gui.l5_tools import L5Workbench, clean_line
from edge_ai_lab.gui.lab_tools import tools_for
from edge_ai_lab.i18n import Translator
from edge_ai_lab.preprocessing import demo_data


def write_image(path, size=(120, 160), shade=90):
    image = np.full((*size, 3), shade, np.uint8)  # the shade makes files differ
    image[20:60, 30:80] = (0, 0, 255)
    cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def photos(tmp_path):
    folder = tmp_path / "poze"
    folder.mkdir()
    return [write_image(folder / f"p{i}.jpg", shade=60 + 20 * i) for i in range(6)]


@pytest.fixture
def dataset(tmp_path, photos):
    folder = datasets.create_dataset(tmp_path / "seturi", "obiecte", ["cana", "cheie"])
    datasets.import_images(folder, photos)
    return folder


# --- datasets ----------------------------------------------------------------------


def test_dataset_names_are_checked(tmp_path):
    root = tmp_path / "seturi"
    assert datasets.create_dataset(root, " Cani ").name == "cani"
    with pytest.raises(datasets.DatasetError) as error:
        datasets.create_dataset(root, "cani")
    assert error.value.key == "l5.error.dataset_exists"
    for bad in ("", "a b", "../x", "ș"):
        with pytest.raises(datasets.DatasetError):
            datasets.create_dataset(root, bad)
    assert datasets.list_datasets(root) == ["cani"]


def test_import_skips_duplicates_and_non_images(tmp_path, photos):
    folder = datasets.create_dataset(tmp_path / "s", "set")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    added, skipped = datasets.import_images(folder, [*photos, tmp_path / "notes.txt"])
    assert len(added) == 6 and skipped == 1
    added, skipped = datasets.import_images(folder, photos[:2])
    assert added == [] and skipped == 2


def test_import_reduces_large_photos_and_keeps_names_unique(tmp_path):
    folder = datasets.create_dataset(tmp_path / "s", "set")
    big = write_image(tmp_path / "mare.png", (900, 2000))
    other = tmp_path / "b"
    other.mkdir()
    same_name = write_image(other / "mare.png", (100, 100), shade=10)
    added, _ = datasets.import_images(folder, [big, same_name], max_side=1000)
    assert [p.name for p in added] == ["mare.jpg", "mare.png"]
    assert cv2.imread(str(added[0])).shape[:2] == (450, 1000)


def test_import_takes_over_labels_and_classes(tmp_path):
    demo_data.generate_images(tmp_path, 3, np.random.default_rng(0))
    source = tmp_path / demo_data.IMAGES_DIR
    folder = datasets.create_dataset(tmp_path / "s", "demo")
    datasets.import_images(folder, sorted(source.glob("*.jpg")))
    assert datasets.read_classes(folder) == list(demo_data.CLASSES)
    summary = datasets.summarize(folder)
    assert summary.annotated == 3 and not summary.invalid
    assert sum(summary.boxes.values()) > 0


def test_classes_can_be_added_renamed_and_removed(dataset):
    image = datasets.list_images(dataset)[0]
    datasets.write_rows(datasets.label_path(image), [(1, 0.5, 0.5, 0.2, 0.2)])
    assert datasets.add_class(dataset, "telefon") == ["cana", "cheie", "telefon"]
    with pytest.raises(datasets.DatasetError):
        datasets.add_class(dataset, "cana")
    with pytest.raises(datasets.DatasetError):
        datasets.add_class(dataset, "doua cuvinte")
    assert datasets.rename_class(dataset, 0, "cana_rosie")[0] == "cana_rosie"
    with pytest.raises(datasets.DatasetError) as error:
        datasets.remove_class(dataset, 1)  # "cheie" has a box
    assert error.value.key == "l5.error.class_used"
    assert datasets.remove_class(dataset, 0) == ["cheie", "telefon"]
    # the box of "cheie" moved from index 1 to 0
    assert datasets.read_rows(datasets.label_path(image))[0][0] == 0


def test_summary_counts_background_and_invalid_rows(dataset):
    images = datasets.list_images(dataset)
    datasets.write_rows(datasets.label_path(images[0]), [(0, 0.5, 0.5, 0.2, 0.3)])
    datasets.write_rows(datasets.label_path(images[1]), [])
    datasets.label_path(images[2]).write_text("7 0.5 0.5 0.1 0.1\nx\n", "utf-8")
    summary = datasets.summarize(dataset)
    assert (summary.images, summary.annotated, summary.background) == (6, 3, 1)
    assert summary.unannotated == 3
    assert summary.boxes[0] == 1
    assert summary.invalid == [f"{images[2].stem}.txt:1", f"{images[2].stem}.txt:2"]


def test_split_uses_only_annotated_images_and_is_reproducible(dataset):
    images = datasets.list_images(dataset)
    for image in images[:5]:
        datasets.write_rows(datasets.label_path(image), [(0, 0.5, 0.5, 0.2, 0.2)])
    counts = datasets.make_split(dataset, val=0.2, seed=3)
    assert counts == {"train": 4, "val": 1, "test": 0}
    split = dataset / datasets.SPLIT_DIR
    first = sorted(p.name for p in (split / "images" / "val").iterdir())
    datasets.make_split(dataset, val=0.2, seed=3)
    assert sorted(p.name for p in (split / "images" / "val").iterdir()) == first
    assert images[5].name not in {p.name for p in split.rglob("*.jpg")}
    yaml = datasets.data_yaml(dataset).read_text(encoding="utf-8")
    assert "val: images/val" in yaml and "test:" not in yaml
    assert "  0: cana\n  1: cheie" in yaml
    assert len(list((split / "labels" / "train").iterdir())) == 4


def test_split_needs_classes_and_enough_images(tmp_path, dataset):
    with pytest.raises(datasets.DatasetError) as error:
        datasets.make_split(dataset)
    assert error.value.key == "l5.error.too_few"
    empty = datasets.create_dataset(tmp_path / "seturi", "gol")
    with pytest.raises(datasets.DatasetError) as error:
        datasets.make_split(empty)
    assert error.value.key == "l5.error.no_classes"
    for image in datasets.list_images(dataset)[:2]:
        datasets.write_rows(datasets.label_path(image), [])
    with pytest.raises(datasets.DatasetError) as error:
        datasets.make_split(dataset, val=0.5, test=0.5)
    assert error.value.key == "l5.error.split_ratio"


# --- models ----------------------------------------------------------------------


def test_lightest_model_is_suggested_and_listed_first():
    ordered = yolo_models.by_weight()
    assert ordered[0] == yolo_models.lightest()
    assert yolo_models.lightest().file == "yolo26n.pt"
    assert [m.params_m for m in ordered] == sorted(m.params_m for m in ordered)
    assert yolo_models.find("yolo26s.pt").name == "YOLO26s"
    assert yolo_models.find("nope.pt") is None


def test_models_folder_can_be_set_by_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(yolo_models.MODELS_ENV, str(tmp_path))
    assert yolo_models.default_models_dir() == tmp_path
    (tmp_path / "yolo26n.pt").write_bytes(b"x")
    yolo_models.main(["list"])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("[ok] yolo26n.pt") and out[0].endswith("(suggested)")
    assert out[1].startswith("[--]")


# --- training process --------------------------------------------------------------


class FakeTrainer:
    epoch = 1
    epochs = 5
    tloss = None

    def __init__(self):
        self.metrics = {
            "metrics/precision(B)": 0.8,
            "metrics/recall(B)": 0.7,
            "metrics/mAP50(B)": 0.75,
            "metrics/mAP50-95(B)": 0.5,
            "val/box_loss": 1.0,
            "val/cls_loss": 0.5,
        }

    @staticmethod
    def label_loss_items(loss, prefix):
        return {"train/box_loss": 1.5, "train/cls_loss": 1.0}


def test_epoch_report():
    report = training.epoch_report(FakeTrainer())
    assert report == {
        "epoch": 2,
        "epochs": 5,
        "train_loss": 2.5,
        "val_loss": 1.5,
        "precision": 0.8,
        "recall": 0.7,
        "map50": 0.75,
        "map50_95": 0.5,
    }


def test_training_reports_a_missing_model(tmp_path, capsys):
    code = training.main(
        [
            "--data",
            "d.yaml",
            "--model",
            str(tmp_path / "x.pt"),
            "--out",
            "r",
            "--name",
            "n",
        ]
    )
    assert code == 2


# --- the workbench -------------------------------------------------------------------


@pytest.fixture
def models_dir(tmp_path):
    folder = tmp_path / "modele"
    folder.mkdir()
    return folder


@pytest.fixture
def bench(qapp, tmp_path, models_dir):
    widget = L5Workbench(Translator("ro"), tmp_path / "L5", models_dir)
    widget.resize(1200, 800)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.train.stop()
    widget.close()


def test_l5_has_the_workbench_tool():
    assert [tool.title_key for tool in tools_for("L5")] == ["l5.tab.tool"]


def test_new_dataset_and_import(bench, photos):
    assert bench.bar.folder is None
    assert not bench.bar.add_files_button.isEnabled()
    bench.bar.create_dataset("cani", ["cana", "cheie"])
    assert bench.bar.folder.name == "cani"
    assert bench.annotate.classes == ["cana", "cheie"]
    assert bench.bar.add_images(photos) == (6, 0)
    assert len(bench.annotate.images) == 6
    assert bench.annotate.current == 0
    assert bench.annotate.images_label.text() == "Adnotate: 0 / 6"


def test_drawing_a_box_saves_the_label_file(bench, photos):
    bench.bar.create_dataset("cani", ["cana", "cheie"])
    bench.bar.add_images(photos)
    canvas = bench.annotate.canvas
    bench.annotate.class_list.setCurrentRow(1)
    rect = canvas.image_rect()
    start = QPoint(
        int(rect.x() + rect.width() * 0.25), int(rect.y() + rect.height() * 0.25)
    )
    end = QPoint(
        int(rect.x() + rect.width() * 0.75), int(rect.y() + rect.height() * 0.5)
    )
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    image = bench.annotate.images[0]
    rows = datasets.read_rows(datasets.label_path(image))
    assert len(rows) == 1
    cls, cx, cy, w, h = rows[0]
    assert cls == 1
    assert (cx, cy, w, h) == pytest.approx((0.5, 0.375, 0.5, 0.25), abs=0.02)
    assert bench.annotate.box_list.count() == 1
    assert bench.annotate.images_label.text() == "Adnotate: 1 / 6"
    assert bench.annotate.image_list.item(0).text().startswith("✓")


def test_moving_changing_and_deleting_a_box(bench, photos):
    bench.bar.create_dataset("cani", ["cana", "cheie"])
    bench.bar.add_images(photos)
    canvas = bench.annotate.canvas
    canvas.add_box(Box(0, 0.1, 0.1, 0.3, 0.3))
    centre = canvas.to_widget(canvas.boxes[0]).center().toPoint()
    rect = canvas.image_rect()
    target = centre + QPoint(int(rect.width() * 0.2), 0)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=centre)
    QTest.mouseMove(canvas, target)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=target)
    path = datasets.label_path(bench.annotate.images[0])
    assert datasets.read_rows(path)[0][1] == pytest.approx(0.4, abs=0.02)
    assert canvas.selected == 0
    bench.annotate.class_list.setCurrentRow(1)  # gives the selected box class 1
    assert datasets.read_rows(path)[0][0] == 1
    canvas.delete_selected()
    assert datasets.read_rows(path) == []
    assert path.exists()  # annotated, without objects


def test_resizing_a_box_by_its_corner(bench, photos):
    bench.bar.create_dataset("cani", ["cana"])
    bench.bar.add_images(photos)
    canvas = bench.annotate.canvas
    canvas.add_box(Box(0, 0.2, 0.2, 0.4, 0.4))
    corner = canvas.to_widget(canvas.boxes[0]).bottomRight()
    target = canvas.to_widget(Box(0, 0, 0, 0.6, 0.6)).bottomRight()
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=corner.toPoint())
    QTest.mouseMove(canvas, target.toPoint())
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=target.toPoint())
    box = canvas.boxes[0]
    assert (box.x1, box.x2, box.y2) == pytest.approx((0.2, 0.6, 0.6), abs=0.02)


def test_relative_coordinates_are_clipped_to_the_image(bench, photos):
    bench.bar.create_dataset("cani", ["cana"])
    bench.bar.add_images(photos)
    canvas = bench.annotate.canvas
    assert canvas.to_relative(QPointF(-50, -50)) == QPointF(0, 0)
    assert Box(0, -0.2, 0.5, 0.5, 1.3).to_row() == pytest.approx(
        (0, 0.25, 0.75, 0.5, 0.5)
    )


def test_navigation_and_background_images(bench, photos):
    bench.bar.create_dataset("cani", ["cana", "cheie"])
    bench.bar.add_images(photos)
    canvas = bench.annotate.canvas
    bench.activateWindow()
    QTest.qWaitForWindowActive(bench)
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key.Key_D)
    assert bench.annotate.current == 1
    QTest.keyClick(canvas, Qt.Key.Key_E)
    assert datasets.read_rows(datasets.label_path(bench.annotate.images[1])) == []
    assert "fără obiecte" in bench.annotate.state.text()
    QTest.keyClick(canvas, Qt.Key.Key_A)
    assert bench.annotate.current == 0
    QTest.keyClick(canvas, Qt.Key.Key_2)
    assert bench.annotate.canvas.current_class == 1


def test_classes_from_the_workbench(bench):
    bench.bar.create_dataset("cani", [])
    bench.annotate.add_class("cana")
    bench.annotate.add_class("cheie")
    assert datasets.read_classes(bench.bar.folder) == ["cana", "cheie"]
    assert bench.annotate.class_list.count() == 2


def test_lightest_model_is_preselected_and_heavier_ones_warn(bench, models_dir):
    train = bench.train
    assert train.selected_model == yolo_models.lightest()
    assert "recomandat" in train.model.itemText(0)
    assert "nedescărcat" in train.model.itemText(0)
    assert "cel mai ușor model" in train.model_hint.text()
    train.model.setCurrentIndex(train.model.count() - 1)
    assert "Recomandarea rămâne YOLO26n" in train.model_hint.text()
    assert train.download_button.isEnabled()
    for model in yolo_models.MODELS:
        (models_dir / model.file).write_bytes(b"x")
    train.retranslate()
    assert "nedescărcat" not in train.model.itemText(0)
    assert not train.download_button.isEnabled()


def annotate_all(bench, photos):
    bench.bar.create_dataset("cani", ["cana", "cheie"])
    bench.bar.add_images(photos)
    for image in bench.annotate.images:
        datasets.write_rows(datasets.label_path(image), [(0, 0.5, 0.5, 0.3, 0.3)])
    bench.train.refresh()


def test_split_from_the_train_tab(bench, photos, models_dir):
    annotate_all(bench, photos)
    assert "Imagini: 6, adnotate: 6" in bench.train.summary.text()
    assert not bench.train.start_button.isEnabled()  # no split, no model yet
    assert bench.train.split() == {"train": 5, "val": 1, "test": 0}
    assert "train: 5, val: 1" in bench.train.split_result.text()
    assert not bench.train.start_button.isEnabled()  # model not downloaded
    (models_dir / "yolo26n.pt").write_bytes(b"x")
    bench.train.refresh()
    assert bench.train.start_button.isEnabled()
    command = bench.train.command()
    assert command[0].endswith("training.py")
    assert command[command.index("--model") + 1].endswith("yolo26n.pt")
    assert command[command.index("--imgsz") + 1] == "320"
    assert command[command.index("--name") + 1] == "cani_yolo26n"


def test_training_progress_is_shown(bench, photos, models_dir, monkeypatch, tmp_path):
    annotate_all(bench, photos)
    bench.train.split()
    (models_dir / "yolo26n.pt").write_bytes(b"x")
    bench.train.refresh()
    progress = {"epoch": 1, "epochs": 2, "train_loss": 2.0, "val_loss": 1.0}
    progress |= {"precision": 0.5, "recall": 0.4, "map50": 0.45, "map50_95": 0.2}
    done = {"save_dir": "runs/x", "best": "runs/x/weights/best.pt", "map50": 0.45}
    script = "\n".join(
        [
            "print('Ultralytics 8.4 \\x1b[1mlog\\x1b[0m')",
            f"print({training.PROGRESS + json.dumps(progress)!r})",
            f"print({training.DONE + json.dumps(done)!r})",
        ]
    )
    fake = tmp_path / "fake_training.py"
    fake.write_text(script, encoding="utf-8")
    monkeypatch.setattr(bench.train, "command", lambda: [str(fake)])
    loop = QEventLoop()
    bench.train.start(sys.executable)
    assert bench.train.running and not bench.train.start_button.isEnabled()
    bench.train.process.finished.connect(lambda *_: QTimer.singleShot(0, loop.quit))
    QTimer.singleShot(30_000, loop.quit)
    loop.exec()
    assert not bench.train.running
    assert bench.train.table.rowCount() == 1
    assert bench.train.table.item(0, 5).text() == "0.450"
    assert bench.train.progress.value() == 2
    assert "Ultralytics 8.4 log" in bench.train.log.toPlainText()
    assert "best.pt" in bench.train.status.text()
    assert bench.train.start_button.isEnabled()


def test_workbench_follows_the_language(bench, photos):
    bench.bar.create_dataset("cani", ["cana"])
    bench._translator.set_language("en")
    assert bench.tabs.tabText(1) == "Train"
    assert bench.annotate.images_label.text() == "Annotated: 0 / 0"
    assert "suggested" in bench.train.model.itemText(0)


def test_output_lines_are_cleaned():
    assert clean_line("epoch 1\r\n") == "epoch 1"
    assert clean_line("10%\r50%\r100% \x1b[32mok\x1b[0m\r\n") == "100% ok"


def test_tool_tab_titles_show_an_ampersand(qapp):
    from edge_ai_lab.gui.pages import LabPage
    from edge_ai_lab.labs import LABS

    page = LabPage(next(lab for lab in LABS if lab.lab_id == "L5"), Translator("en"))
    assert page.tabs.tabText(1) == "Annotation && training"  # shown as "&"


def test_import_dialogs_open_in_the_l4_demo_images(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    l4_images = tmp_path / "L4" / "date_demo" / "imagini"
    widget = L5Workbench(
        Translator("ro"), tmp_path / "L5", tmp_path / "m", l4_images=l4_images
    )
    bar = widget.bar
    assert bar.start_folder() == ""  # nothing generated in L4 yet
    assert "imagini" in bar.add_folder_button.toolTip()

    demo_data.generate(l4_images.parent, image_count=3)
    assert bar.start_folder() == str(l4_images)
    bar.create_dataset("demo", [])
    asked = []

    def choose(parent, title, start):
        asked.append(start)
        return start

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    bar.add_folder_button.click()
    assert asked == [str(l4_images)]
    assert datasets.read_classes(bar.folder) == list(demo_data.CLASSES)
    assert datasets.summarize(bar.folder).annotated == 3
