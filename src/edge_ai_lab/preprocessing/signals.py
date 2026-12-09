"""Signal preprocessing: validation, filtering, normalisation and features.

Input files use the CSV format exported in L2 (``timp_s, sursa, canal,
valoare, unitate``); labelled intervals use ``start_s, stop_s, eticheta``.
"""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, stats

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Config = dict[str, Any]

DEFAULT_CONFIG: Config = {
    "sursa": 1,
    "canal": 0,
    "prag_impulsuri": 4.0,  # robust deviations (MAD) from the local median
    "gol_maxim_s": 0.2,  # shorter gaps are interpolated
    "filtre": [
        {"tip": "opreste_banda", "frecventa": 50, "q": 30},
        {"tip": "trece_jos", "frecventa": 15, "ordin": 4},
    ],
    "normalizare": "zscore",
    "fereastra_s": 2.0,
    "suprapunere": 0.5,
}
FILTER_KINDS = ("opreste_banda", "trece_sus", "trece_jos", "median")
NORMALIZATIONS = ("zscore", "minmax", "niciuna")
BANDS_HZ = ((0.5, 3.0), (3.0, 10.0), (10.0, 50.0))
HAMPEL_HALF_WINDOW = 10  # neighbours on each side: a 21-sample window
FEATURE_NAMES = (
    "medie",
    "abatere_std",
    "rms",
    "varf_varf",
    "asimetrie",
    "aplatizare",
    "treceri_zero_hz",
    "frecv_dominanta_hz",
    "centroid_spectral_hz",
    *(f"putere_{low:g}_{high:g}_hz" for low, high in BANDS_HZ),
)


@dataclass(frozen=True)
class Recording:
    """All samples of a CSV file; missing values are NaN."""

    time: FloatArray
    source: IntArray
    channel: IntArray
    value: FloatArray
    unit: tuple[str, ...]

    def channels(self) -> list[tuple[int, int, str]]:
        """Return the distinct ``(source, channel, unit)`` triples, sorted."""
        seen = {
            (int(s), int(c), u)
            for s, c, u in zip(self.source, self.channel, self.unit, strict=True)
        }
        return sorted(seen)

    def select(self, source: int, channel: int) -> tuple[FloatArray, FloatArray]:
        """Return the time and value arrays of one channel, in file order."""
        mask = (self.source == source) & (self.channel == channel)
        return self.time[mask], self.value[mask]


@dataclass(frozen=True)
class Interval:
    """A labelled time interval."""

    start: float
    stop: float
    label: str


@dataclass
class ValidationReport:
    """What validation found and corrected in one channel."""

    rate_hz: float = 0.0
    duplicates: int = 0
    missing_values: int = 0
    gaps: list[tuple[float, float]] = field(default_factory=list)
    spikes: int = 0
    skipped_filters: list[str] = field(default_factory=list)


@dataclass
class FeatureTable:
    """One row of features for each window."""

    starts: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    rows: list[list[float]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def column(self, name: str) -> FloatArray:
        """Return the values of feature ``name`` for every window."""
        index = FEATURE_NAMES.index(name)
        return np.array([row[index] for row in self.rows], dtype=np.float64)

    def save_csv(self, path: Path) -> None:
        """Write the table in the format of the guide's ``semnale.py``."""
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["start_s", "eticheta", *FEATURE_NAMES])
            for start, label, row in zip(
                self.starts, self.labels, self.rows, strict=True
            ):
                writer.writerow([f"{start:g}", label, *(f"{v:.6g}" for v in row)])


@dataclass
class SignalResult:
    """Every stage of the pipeline, for display and export."""

    time: FloatArray
    validated: FloatArray
    processed: FloatArray
    report: ValidationReport
    table: FeatureTable


def load_recording(path: Path) -> Recording:
    """Read a CSV file with samples; empty values become NaN."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return Recording(
        time=np.array([float(r["timp_s"]) for r in rows], dtype=np.float64),
        source=np.array([int(r["sursa"]) for r in rows], dtype=np.int64),
        channel=np.array([int(r["canal"]) for r in rows], dtype=np.int64),
        value=np.array(
            [float(r["valoare"]) if r["valoare"] else np.nan for r in rows],
            dtype=np.float64,
        ),
        unit=tuple(r["unitate"] for r in rows),
    )


def load_intervals(path: Path) -> list[Interval]:
    """Read the labelled intervals (``start_s, stop_s, eticheta``)."""
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            Interval(float(r["start_s"]), float(r["stop_s"]), r["eticheta"])
            for r in csv.DictReader(handle)
        ]


def validate(
    time: FloatArray, value: FloatArray, config: Config
) -> tuple[FloatArray, FloatArray, ValidationReport]:
    """Resample a channel on a uniform time grid and repair its defects.

    Gaps longer than ``gol_maxim_s`` stay NaN: no data is invented there.
    Spikes are found with a Hampel filter and replaced by the local median.
    """
    report = ValidationReport()
    _, first = np.unique(time, return_index=True)  # first occurrence, sorted
    report.duplicates = len(time) - len(first)
    t_raw, x_raw = time[first], value[first]
    present = ~np.isnan(x_raw)
    report.missing_values = int((~present).sum())
    t_raw, x_raw = t_raw[present], x_raw[present]

    step = float(np.median(np.diff(t_raw)))
    report.rate_hz = float(round(1 / step))
    t = np.arange(t_raw[0], t_raw[-1] + step / 2, 1 / report.rate_hz)
    x = np.interp(t, t_raw, x_raw)
    for i in map(int, np.flatnonzero(np.diff(t_raw) > config["gol_maxim_s"])):
        report.gaps.append((float(t_raw[i]), float(t_raw[i + 1])))
        x[(t > t_raw[i]) & (t < t_raw[i + 1])] = np.nan

    k = HAMPEL_HALF_WINDOW
    neighbours = sliding_window_view(np.pad(x, k, mode="reflect"), 2 * k + 1)
    median = np.median(neighbours, axis=1)
    mad = 1.4826 * np.median(np.abs(neighbours - median[:, None]), axis=1)
    spikes = np.abs(x - median) > config["prag_impulsuri"] * mad
    report.spikes = int(spikes.sum())
    x[spikes] = median[spikes]
    return t, x, report


def valid_blocks(x: FloatArray) -> list[slice]:
    """Return the contiguous runs without NaN; each is filtered on its own."""
    ok = np.concatenate([[False], ~np.isnan(x), [False]])
    edges = np.flatnonzero(np.diff(ok.astype(np.int8)))
    return [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def apply_filter(
    x: FloatArray, rate: float, spec: dict[str, Any], report: ValidationReport
) -> FloatArray:
    """Apply one zero-phase filter, block by block.

    Filters at or above the Nyquist frequency (``rate / 2``) cannot act on
    this signal: they are skipped and listed in ``report.skipped_filters``.
    """
    kind = spec["tip"]
    y = x.copy()
    if kind == "median":
        size = int(spec.get("lungime", 5)) | 1  # odd length
        for block in valid_blocks(x):
            y[block] = signal.medfilt(x[block], size)
        return y
    freq = float(spec["frecventa"])
    if freq >= rate / 2:
        report.skipped_filters.append(f"{kind} {freq:g} Hz")
        return y
    if kind == "opreste_banda":
        sos = signal.tf2sos(*signal.iirnotch(freq, spec.get("q", 30), rate))
    else:
        btype = {"trece_jos": "lowpass", "trece_sus": "highpass"}[kind]
        order = spec.get("ordin", 4)
        sos = signal.butter(order, freq, btype, fs=rate, output="sos")
    for block in valid_blocks(x):
        if block.stop - block.start > 3 * 2 * len(sos):  # long enough to pad
            y[block] = signal.sosfiltfilt(sos, x[block])
    return y


def normalize(x: FloatArray, method: str) -> FloatArray:
    """Scale ``x``: ``zscore``, ``minmax`` or ``niciuna`` (unchanged)."""
    if method == "zscore":
        return (x - np.nanmean(x)) / np.nanstd(x)
    if method == "minmax":
        low, high = np.nanmin(x), np.nanmax(x)
        return (x - low) / (high - low)
    return x


def features(x: FloatArray, rate: float) -> list[float]:
    """Return the statistical and spectral features of one window.

    The order is that of :data:`FEATURE_NAMES`.
    """
    centered = x - x.mean()
    freqs, power = signal.welch(x, rate, nperseg=min(len(x), 256))
    freqs = np.asarray(freqs, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    crossings = np.sum(np.diff(np.sign(centered)) != 0) / 2 / (len(x) / rate)
    values = [
        x.mean(),
        x.std(),
        np.sqrt(np.mean(x**2)),
        np.ptp(x),
        stats.skew(x),
        stats.kurtosis(x),
        crossings,
        freqs[int(np.argmax(power[1:])) + 1],
        np.sum(freqs * power) / np.sum(power),
    ]
    for low, high in BANDS_HZ:
        band = (freqs >= low) & (freqs < high)
        values.append(np.trapezoid(power[band], freqs[band]))
    return [float(v) for v in values]


def label_at(intervals: list[Interval] | None, start: float, stop: float) -> str | None:
    """Return the label of the interval containing ``[start, stop]``.

    Without intervals every window gets an empty label; a window that is not
    fully inside one interval gets ``None`` and is dropped.
    """
    if intervals is None:
        return ""
    for interval in intervals:
        if interval.start <= start and stop <= interval.stop:
            return interval.label
    return None


def segment(
    t: FloatArray,
    x: FloatArray,
    rate: float,
    config: Config,
    intervals: list[Interval] | None = None,
) -> FeatureTable:
    """Split the signal into windows and compute the features of each.

    Windows containing gaps or spanning two labelled intervals are dropped.
    """
    length = int(config["fereastra_s"] * rate)
    step = max(1, int(length * (1 - config["suprapunere"])))
    table = FeatureTable()
    for start in range(0, len(x) - length + 1, step):
        window = x[start : start + length]
        if np.isnan(window).any():
            continue
        label = label_at(intervals, float(t[start]), float(t[start + length - 1]))
        if label is None:
            continue
        table.starts.append(round(float(t[start]), 3))
        table.labels.append(label)
        table.rows.append(features(window, rate))
    return table


def run(
    recording: Recording,
    config: Config,
    intervals: list[Interval] | None = None,
) -> SignalResult:
    """Run the whole chain: validation, filters, normalisation, features."""
    time, value = recording.select(config["sursa"], config["canal"])
    t, x, report = validate(time, value, config)
    y = x
    for spec in config["filtre"]:
        y = apply_filter(y, report.rate_hz, spec, report)
    y = normalize(y, config["normalizare"])
    table = segment(t, y, report.rate_hz, config, intervals)
    return SignalResult(t, x, y, report, table)


def load_config(path: Path) -> Config:
    """Return the defaults updated with the ``semnale`` section of a file."""
    config = dict(DEFAULT_CONFIG)
    with path.open(encoding="utf-8") as handle:
        config.update(json.load(handle).get("semnale", {}))
    return config
