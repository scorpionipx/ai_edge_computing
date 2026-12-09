"""The L4 preprocessing library, checked against the guide's reference results."""

import numpy as np
import pytest

from edge_ai_lab.preprocessing import demo_data, images, signals

IMAGE_COUNT = 20


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    demo_data.generate(folder, image_count=IMAGE_COUNT)
    return folder


@pytest.fixture(scope="session")
def recording(demo_dir):
    return signals.load_recording(demo_dir / demo_data.SIGNALS_FILE)


@pytest.fixture(scope="session")
def intervals(demo_dir):
    return signals.load_intervals(demo_dir / demo_data.LABELS_FILE)


@pytest.fixture(scope="session")
def result(recording, intervals):
    return signals.run(recording, dict(signals.DEFAULT_CONFIG), intervals)


# --- demo data ----------------------------------------------------------------


def test_demo_data_files(demo_dir):
    image_dir = demo_dir / demo_data.IMAGES_DIR
    assert len(list(image_dir.glob("*.jpg"))) == IMAGE_COUNT
    assert len(list(image_dir.glob("img_*.txt"))) == IMAGE_COUNT
    assert images.class_names(image_dir) == list(demo_data.CLASSES)


def test_demo_data_is_reproducible(demo_dir, tmp_path):
    rng = np.random.default_rng(demo_data.DEFAULT_SEED)
    demo_data.generate_signals(tmp_path, rng)
    name = demo_data.SIGNALS_FILE
    assert (tmp_path / name).read_bytes() == (demo_dir / name).read_bytes()

    other = tmp_path / "other"
    other.mkdir()
    demo_data.generate_signals(other, np.random.default_rng(1))
    assert (other / name).read_bytes() != (demo_dir / name).read_bytes()


def test_recording_lists_channels(recording):
    assert recording.channels() == [(1, 0, "mm/s2"), (1, 1, "mC")]
    assert len(recording.time) == 50125


# --- reference results (section 10 of the L4 guide) ------------------------------


def test_validation_matches_reference(result):
    report = result.report
    assert report.rate_hz == 200
    assert report.duplicates == 23
    assert report.missing_values == 57
    assert report.spikes == 89
    assert [(round(a, 2), round(b, 2)) for a, b in report.gaps] == [(90.0, 91.5)]
    assert report.skipped_filters == []


def test_segmentation_matches_reference(result):
    labels = result.table.labels
    assert len(result.table) == 225
    assert {name: labels.count(name) for name in set(labels)} == {
        "alergare": 76,
        "mers": 73,
        "repaus": 76,
    }
    dominant = result.table.column("frecv_dominanta_hz")
    by_label = np.array(labels)
    assert dominant[by_label == "mers"].mean() == pytest.approx(1.5625)
    assert dominant[by_label == "alergare"].mean() == pytest.approx(3.125)


def test_filters_above_nyquist_are_skipped(recording, intervals):
    config = dict(signals.DEFAULT_CONFIG, canal=1)
    report = signals.run(recording, config, intervals).report
    assert report.rate_hz == 10
    assert report.skipped_filters == ["opreste_banda 50 Hz", "trece_jos 15 Hz"]


def test_feature_csv_format(result, tmp_path):
    path = tmp_path / "caracteristici.csv"
    result.table.save_csv(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == ["start_s", "eticheta", *signals.FEATURE_NAMES]
    assert len(lines) == 1 + len(result.table)


# --- signal building blocks ------------------------------------------------------


def test_hampel_finds_isolated_spikes():
    rate = 100
    t = np.arange(0, 10, 1 / rate)
    x = np.sin(2 * np.pi * t) + np.random.default_rng(0).normal(0, 0.01, t.size)
    clean = x.copy()
    x[[100, 450, 800]] += 50
    _, fixed, report = signals.validate(t, x, signals.DEFAULT_CONFIG)
    assert report.spikes == 3
    assert np.abs(fixed - clean).max() < 0.1


def test_short_gaps_are_interpolated_long_gaps_stay_empty():
    t = np.arange(0, 10, 0.01)
    keep = ~(((t > 2) & (t < 2.05)) | ((t > 5) & (t < 6)))
    x = np.sin(t)
    tv, xv, report = signals.validate(t[keep], x[keep], signals.DEFAULT_CONFIG)
    assert len(report.gaps) == 1
    assert np.isnan(xv[(tv > 5.01) & (tv < 5.99)]).all()
    assert not np.isnan(xv[(tv > 2) & (tv < 2.05)]).any()


def test_notch_removes_mains_hum():
    rate = 200
    t = np.arange(0, 20, 1 / rate)
    slow = np.sin(2 * np.pi * 2 * t)
    x = slow + np.sin(2 * np.pi * 50 * t)
    spec = {"tip": "opreste_banda", "frecventa": 50, "q": 30}
    y = signals.apply_filter(x, rate, spec, signals.ValidationReport())
    middle = slice(rate, -rate)  # away from the edges
    assert np.abs(y - slow)[middle].max() < 0.05


def test_filters_run_on_each_valid_block():
    x = np.concatenate([np.ones(200), [np.nan] * 10, np.ones(200)])
    assert signals.valid_blocks(x) == [slice(0, 200), slice(210, 410)]
    spec = {"tip": "trece_jos", "frecventa": 10}
    y = signals.apply_filter(x, 100, spec, signals.ValidationReport())
    assert np.isnan(y[200:210]).all()
    assert np.allclose(y[:200], 1) and np.allclose(y[210:], 1)


@pytest.mark.parametrize(
    ("method", "low", "high"), [("zscore", None, None), ("minmax", 0, 1)]
)
def test_normalization(method, low, high):
    y = signals.normalize(np.array([2.0, 4.0, 6.0, np.nan]), method)
    if method == "zscore":
        assert np.nanmean(y) == pytest.approx(0)
        assert np.nanstd(y) == pytest.approx(1)
    else:
        assert (np.nanmin(y), np.nanmax(y)) == (low, high)


def test_windows_crossing_labels_or_gaps_are_dropped():
    rate = 10
    t = np.arange(0, 10, 1 / rate)
    x = np.sin(t)
    x[75] = np.nan  # a gap at 7.5 s
    intervals = [signals.Interval(0, 5, "a"), signals.Interval(5, 10, "b")]
    config = dict(signals.DEFAULT_CONFIG, fereastra_s=1.0, suprapunere=0.5)
    table = signals.segment(t, x, rate, config, intervals)
    # 4.5 s spans both labels; 7.0 s and 7.5 s contain the gap
    assert table.starts == [
        0,
        0.5,
        1,
        1.5,
        2,
        2.5,
        3,
        3.5,
        4,
        5,
        5.5,
        6,
        6.5,
        8,
        8.5,
        9,
    ]
    assert table.labels == ["a"] * 9 + ["b"] * 7


# --- images -------------------------------------------------------------------


def make_item(width=640, height=480):
    image = np.zeros((height, width, 3), np.uint8)
    corners = np.array([[100.0, 50.0, 200.0, 150.0]])
    return images.Annotated(image, np.array([2]), corners)


def no_augmentation(**changes):
    config = dict(images.DEFAULT_CONFIG)
    config.update(rotatie_grade=0, scalare=0, translatie=0, oglindire=0, luminozitate=0)
    config.update(changes)
    return config


def test_yolo_and_corners_round_trip():
    boxes = np.array([[0.5, 0.5, 0.25, 0.5], [0.1, 0.2, 0.1, 0.1]])
    corners = images.to_corners(boxes, 640, 480)
    assert corners[0].tolist() == [240, 120, 400, 360]
    assert np.allclose(images.to_yolo(corners, 640, 480), boxes)


def test_label_files_round_trip(tmp_path):
    path = tmp_path / "a.txt"
    images.write_labels(path, np.array([1, 0]), np.array([[0.5] * 4, [0.25] * 4]))
    classes, boxes = images.read_labels(path)
    assert classes.tolist() == [1, 0]
    assert boxes.tolist() == [[0.5] * 4, [0.25] * 4]
    assert images.read_labels(tmp_path / "missing.txt")[0].size == 0


def test_letterbox_keeps_aspect_and_moves_boxes():
    boxed = images.letterbox(make_item(), 320)
    assert boxed.image.shape == (320, 320, 3)
    assert (boxed.image[:40] == images.PAD_VALUE).all()  # 480 -> 240 high
    assert boxed.corners.tolist() == [[50, 65, 100, 115]]


def test_mirroring_mirrors_the_boxes():
    item = make_item()
    rng = np.random.default_rng(0)
    moved = images.random_affine(item, no_augmentation(oglindire=1.0), rng)
    assert np.allclose(moved.corners, [[440, 50, 540, 150]])


class FixedRng:
    """Stands in for a random generator: every draw is ``value``."""

    def __init__(self, value):
        self.value = value

    def uniform(self, low, high, size=None):
        return self.value if size is None else np.full(size, self.value)

    def random(self):
        return 1.0  # never mirror


def test_objects_pushed_out_of_the_image_are_dropped():
    item = make_item()
    item.corners = np.array([[0.0, 0.0, 80.0, 60.0], [300.0, 200.0, 340.0, 240.0]])
    item.classes = np.array([0, 1])
    config = no_augmentation(translatie=0.1)  # shift by -64, -48 px
    moved = images.random_affine(item, config, FixedRng(-1.0))
    assert moved.classes.tolist() == [1]  # 4 % of the first object stays visible
    assert np.allclose(moved.corners, [[236, 152, 276, 192]])


def test_photometric_changes_pixels_not_size():
    image = np.full((60, 80, 3), 120, np.uint8)
    config = dict(images.DEFAULT_CONFIG)
    out = images.random_photometric(image, config, np.random.default_rng(1))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert not np.array_equal(out, image)


def test_preprocess_options(demo_dir):
    path = images.list_images(demo_dir / demo_data.IMAGES_DIR)[0]
    item = images.load(path)
    config = dict(images.DEFAULT_CONFIG, tonuri_gri=True, filtru="median")
    out = images.preprocess(item, config)
    assert out.image.shape == (640, 640, 3)
    assert np.array_equal(out.image[..., 0], out.image[..., 2])  # grey
    tensor = images.to_tensor(out.image)
    assert tensor.shape == (3, 640, 640) and tensor.max() <= 1


def test_yolo_export(demo_dir, tmp_path):
    out = tmp_path / "set_yolo"
    calls = []
    config = dict(images.DEFAULT_CONFIG)
    counts = images.export_yolo(
        demo_dir / demo_data.IMAGES_DIR,
        out,
        config,
        progress=lambda *a: calls.append(a),
    )
    assert counts == {"train": 14 * 3, "val": 4, "test": 2}
    assert calls[-1] == (IMAGE_COUNT, IMAGE_COUNT)
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml and "  2: triunghi" in yaml

    stems = {
        subset: {p.stem.split("_aug")[0] for p in (out / "images" / subset).iterdir()}
        for subset in images.SUBSETS
    }
    assert not stems["train"] & stems["val"] and not stems["train"] & stems["test"]
    assert not any("_aug" in p.stem for p in (out / "images" / "val").iterdir())
    for label in (out / "labels").rglob("*.txt"):
        _, boxes = images.read_labels(label)
        assert ((boxes >= 0) & (boxes <= 1)).all()
