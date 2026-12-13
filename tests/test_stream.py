"""Live processing of a looping data stream, and CSV import."""

import numpy as np
import pytest

from edge_ai_lab.preprocessing import demo_data, signals, stream


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stream")
    demo_data.generate(folder, image_count=1)
    recording = signals.load_recording(folder / demo_data.SIGNALS_FILE)
    intervals = signals.load_intervals(folder / demo_data.LABELS_FILE)
    return recording, intervals


def play(source, processor, seconds, chunk=0.5):
    clock = 0.0
    while clock < seconds:
        clock += chunk
        processor.push(*source.read(clock))


def recording_of(time, values):
    count = len(time)
    return signals.Recording(
        time=np.asarray(time, dtype=np.float64),
        source=np.ones(count, dtype=np.int64),
        channel=np.zeros(count, dtype=np.int64),
        value=np.asarray(values, dtype=np.float64),
        unit=("u",) * count,
    )


def test_stream_loops_forever_with_growing_time(demo):
    recording, intervals = demo
    source = stream.LoopingStream(recording, 1, 0, intervals)
    assert source.rate == demo_data.ACCEL_RATE
    first, _ = source.read(source.period - 1)
    assert source.loops == 0
    rest, _ = source.read(source.period + 5)
    assert source.loops == 1
    times = np.concatenate([first, rest])
    assert np.all(np.diff(times) >= 0)  # duplicates repeat a time, never go back
    assert times[-1] > source.period
    _, file_values = recording.select(1, 0)
    assert len(first) + len(rest) > len(file_values)
    assert source.read(source.period + 5)[0].size == 0  # nothing read twice


def test_stream_labels_repeat_in_every_loop(demo):
    recording, intervals = demo
    source = stream.LoopingStream(recording, 1, 0, intervals)
    period = source.period
    assert source.label(1, 3) == source.label(period + 1, period + 3) == "repaus"
    assert source.label(21, 23) == "mers"
    assert source.label(period - 1, period + 1) is None  # spans the loop
    assert stream.LoopingStream(recording, 1, 0).label(1, 3) == ""


def test_online_processing_matches_the_offline_report(demo):
    recording, intervals = demo
    config = dict(signals.DEFAULT_CONFIG)
    offline = signals.run(recording, config, intervals)
    source = stream.LoopingStream(recording, 1, 0, intervals)
    processor = stream.OnlineProcessor(source.rate, config, source.label)
    play(source, processor, 2 * source.period + 1)

    stats = processor.stats
    report = offline.report
    assert stats.duplicates == 2 * report.duplicates
    assert stats.missing_values == 2 * report.missing_values
    assert stats.gaps == 2 * len(report.gaps)
    assert abs(stats.spikes - 2 * report.spikes) <= 0.1 * 2 * report.spikes
    assert stats.windows > len(offline.table)

    index = signals.FEATURE_NAMES.index("frecv_dominanta_hz")
    for label in ("mers", "alergare"):
        online = [w.values[index] for w in processor.windows if w.label == label]
        rows = zip(offline.table.rows, offline.table.labels, strict=True)
        expected = [row[index] for row, name in rows if name == label]
        assert np.median(online) == pytest.approx(np.median(expected))

    shown = processor.out_t[-1] - processor.out_t[0]
    assert shown <= stream.DISPLAY_S + 1e-9
    assert processor.raw_t[-1] - processor.raw_t[0] <= stream.DISPLAY_S + 1e-9


def test_processing_is_causal():
    rate = 100.0
    t = np.arange(0, 20, 1 / rate)
    x = np.sin(2 * np.pi * 2 * t) + 0.1 * np.sin(2 * np.pi * 30 * t)
    config = dict(signals.DEFAULT_CONFIG, normalizare="niciuna")

    whole = stream.OnlineProcessor(rate, config, display_s=60)
    whole.push(t, x)
    parts = stream.OnlineProcessor(rate, config, display_s=60)
    for chunk in np.array_split(np.arange(len(t)), 37):
        parts.push(t[chunk], x[chunk])
    np.testing.assert_allclose(parts.out_x, whole.out_x, atol=1e-9)

    half = stream.OnlineProcessor(rate, config, display_s=60)
    half.push(t[:1000], x[:1000])
    # the future does not change what was already produced
    done = len(half.out_x)
    np.testing.assert_allclose(half.out_x, whole.out_x[:done], atol=1e-9)
    # the Hampel test waits for k samples after the newest one
    assert half.out_t[-1] == pytest.approx(t[999 - signals.HAMPEL_HALF_WINDOW])


def test_long_gap_resets_the_processing():
    rate = 50.0
    t = np.concatenate([np.arange(0, 5, 1 / rate), np.arange(6, 11, 1 / rate)])
    x = np.sin(t)
    processor = stream.OnlineProcessor(rate, dict(signals.DEFAULT_CONFIG))
    processor.push(t, x)
    assert processor.stats.gaps == 1
    assert np.isnan(processor.out_x).sum() == 1  # breaks the plotted line
    assert not np.any((processor.out_t > 5) & (processor.out_t < 6))


def test_filters_above_nyquist_are_reported():
    config = dict(signals.DEFAULT_CONFIG)  # 50 Hz notch, 15 Hz low-pass
    processor = stream.OnlineProcessor(20.0, config)
    assert processor.stats.skipped_filters == ["opreste_banda 50 Hz", "trece_jos 15 Hz"]


def test_stream_needs_two_samples():
    with pytest.raises(ValueError):
        stream.LoopingStream(recording_of([0.0], [1.0]), 1, 0)


def test_load_csv_reads_the_l2_format(tmp_path):
    path = tmp_path / "l2.csv"
    path.write_text(
        "timp_s,sursa,canal,valoare,unitate\n0,1,0,5,mV\n0.1,1,0,,mV\n",
        encoding="utf-8",
    )
    loaded = signals.load_csv(path)
    assert loaded.channels() == [(1, 0, "mV")]
    assert np.isnan(loaded.value[1])


def test_load_csv_reads_numeric_columns(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(
        "time;ax;ay\n0,00;1,5;2\n0,01;1,6;x\n0,02;1,7;4\n", encoding="utf-8"
    )
    loaded = signals.load_csv(path)
    assert loaded.channels() == [(1, 0, "ax"), (1, 1, "ay")]
    time, ax = loaded.select(1, 0)
    np.testing.assert_allclose(time, [0, 0.01, 0.02])
    np.testing.assert_allclose(ax, [1.5, 1.6, 1.7])
    _, ay = loaded.select(1, 1)
    assert np.isnan(ay[1])  # not a number: a missing value


def test_load_csv_without_time_uses_the_given_rate(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("\n".join(str(v) for v in range(10)) + "\n", encoding="utf-8")
    loaded = signals.load_csv(path, rate=4)
    time, values = loaded.select(1, 0)
    np.testing.assert_allclose(time, np.arange(10) / 4)
    np.testing.assert_allclose(values, np.arange(10))
    assert stream.LoopingStream(loaded, 1, 0).rate == 4


def test_load_csv_rejects_files_without_numbers(tmp_path):
    path = tmp_path / "text.csv"
    path.write_text("name\nana\n", encoding="utf-8")
    with pytest.raises(ValueError):
        signals.load_csv(path)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        signals.load_csv(empty)
