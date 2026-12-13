"""Live (online) signal processing: a looping data stream and its processor.

Offline (:func:`signals.run`) the whole file is known, so filters can run
forwards and backwards (zero phase) and the normalisation can use the
statistics of the entire signal. A live stream only has the past, so
:class:`OnlineProcessor` does the same steps causally, chunk by chunk:

1. validation – duplicates and out-of-order samples are dropped, missing
   values skipped, the samples resampled on a uniform grid; a gap longer
   than ``gol_maxim_s`` resets the processing (no data is invented);
2. spikes – the Hampel test needs ``k`` samples after the one it checks,
   so every sample leaves this step ``k`` samples (:data:`HAMPEL_HALF_WINDOW`)
   late; a one-sided window would mistake every steep slope for a spike;
3. filters – the same designs, applied with ``sosfilt`` and kept state, so
   they add a delay that the offline ``sosfiltfilt`` does not have;
4. normalisation – with the statistics of the last :data:`NORM_HISTORY_S`;
5. windows – the features of each complete window, as soon as it is full.

:class:`LoopingStream` replays one channel of a recording forever, with its
defects, so the processor can be watched on a never-ending stream.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from edge_ai_lab.preprocessing.signals import (
    HAMPEL_HALF_WINDOW,
    Config,
    FloatArray,
    Interval,
    Recording,
    ValidationReport,
    features,
    filter_sos,
    label_at,
    median_length,
)

NORM_HISTORY_S = 5.0
DISPLAY_S = 10.0
MAX_WINDOWS = 300  # feature rows kept for display

Labeler = Callable[[float, float], str | None]


def estimate_rate(time: FloatArray) -> float:
    """Return the sampling rate of a channel (median step, rounded)."""
    steps = np.diff(np.unique(time))
    if not len(steps):
        raise ValueError("at least two samples are needed")
    return float(max(1, round(1 / float(np.median(steps)))))


class LoopingStream:
    """Replay one channel of a recording as an endless stream.

    Stream time starts at 0; after the last sample the file starts again
    one sampling step later, so time keeps growing. The samples keep their
    defects (duplicates, missing values, spikes, gaps): handling them is the
    processor's job.
    """

    def __init__(
        self,
        recording: Recording,
        source: int,
        channel: int,
        intervals: list[Interval] | None = None,
    ):
        time, value = recording.select(source, channel)
        if len(np.unique(time)) < 2:
            raise ValueError("at least two samples are needed")
        order = np.argsort(time, kind="stable")
        self.start = float(time[order[0]])
        self._time = time[order] - self.start
        self._value = value[order]
        self.rate = estimate_rate(time)
        self.period = float(self._time[-1]) + 1 / self.rate
        self.intervals = intervals
        self.loops = 0
        self._index = 0

    def read(self, until: float) -> tuple[FloatArray, FloatArray]:
        """Return the samples not read yet whose stream time is ``<= until``."""
        times: list[FloatArray] = []
        values: list[FloatArray] = []
        while True:
            base = self.loops * self.period
            stop = int(np.searchsorted(self._time + base, until, side="right"))
            times.append(self._time[self._index : stop] + base)
            values.append(self._value[self._index : stop])
            self._index = stop
            if stop < len(self._time):
                break
            self.loops += 1
            self._index = 0
        return np.concatenate(times), np.concatenate(values)

    def label(self, start: float, stop: float) -> str | None:
        """Return the label of a window (stream times), as offline."""
        if self.intervals is None:
            return ""
        loop = int(start // self.period)
        if int(stop // self.period) != loop:
            return None  # the window spans the end of the file
        shift = self.start - loop * self.period
        return label_at(self.intervals, start + shift, stop + shift)


@dataclass
class LiveStats:
    """What the processor received, repaired and produced so far."""

    received: int = 0
    duplicates: int = 0
    missing_values: int = 0
    gaps: int = 0
    spikes: int = 0
    windows: int = 0
    skipped_filters: list[str] = field(default_factory=list)


@dataclass
class Window:
    """The features of one complete window."""

    start: float
    label: str
    values: list[float]


class _Filter:
    """A causal filter with its state (second-order sections or median)."""

    def __init__(self, spec: dict[str, Any], rate: float, report: ValidationReport):
        self.median = median_length(spec) if spec["tip"] == "median" else 0
        self.sos = None if self.median else filter_sos(spec, rate, report)
        self.state: FloatArray | None = None
        self.tail = np.empty(0)

    def __call__(self, x: FloatArray) -> FloatArray:
        if self.median:
            data = np.concatenate([self.tail, x])
            if len(self.tail) < self.median - 1:  # start: repeat the first value
                pad = np.full(self.median - 1 - len(self.tail), data[0])
                data = np.concatenate([pad, data])
            self.tail = data[-(self.median - 1) :] if self.median > 1 else np.empty(0)
            windows = sliding_window_view(data, self.median)
            return np.asarray(np.median(windows, axis=1), dtype=np.float64)
        if self.sos is None:
            return x
        if self.state is None:  # start in steady state: no transient
            self.state = signal.sosfilt_zi(self.sos) * x[0]
        y, self.state = signal.sosfilt(self.sos, x, zi=self.state)
        return np.asarray(y, dtype=np.float64)


class OnlineProcessor:
    """Process a stream causally with the same configuration as offline."""

    def __init__(
        self,
        rate: float,
        config: Config,
        labeler: Labeler | None = None,
        display_s: float = DISPLAY_S,
    ):
        self.rate = rate
        self.config = config
        self.labeler = labeler
        self.display_s = display_s
        self.stats = LiveStats()
        self._specs = config["filtre"]
        self.length = max(2, int(config["fereastra_s"] * rate))
        self.step = max(1, int(self.length * (1 - config["suprapunere"])))
        self.windows: list[Window] = []
        # display history: samples as received, and the processed grid
        self.raw_t = np.empty(0)
        self.raw_x = np.empty(0)
        self.out_t = np.empty(0)
        self.out_x = np.empty(0)
        self._last_t = -np.inf
        self._last_x = np.nan
        self._reset()

    def _reset(self) -> None:
        """Start again after a long gap: no state crosses missing data."""
        report = ValidationReport()
        self._filters = [_Filter(spec, self.rate, report) for spec in self._specs]
        self.stats.skipped_filters = report.skipped_filters
        self._next_t: float | None = None
        self._hampel_t = np.empty(0)
        self._hampel_x = np.empty(0)
        self._history = np.empty(0)  # filtered values for normalisation
        self._win_t = np.empty(0)
        self._win_x = np.empty(0)

    def push(self, t: FloatArray, x: FloatArray) -> list[Window]:
        """Process new samples; return the windows completed by them."""
        self.stats.received += len(t)
        if len(t):
            self.raw_t = np.concatenate([self.raw_t, t])
            self.raw_x = np.concatenate([self.raw_x, x])
        previous = np.concatenate([[self._last_t], np.maximum.accumulate(t)])[:-1]
        fresh = t > previous
        self.stats.duplicates += int((~fresh).sum())
        t, x = t[fresh], x[fresh]
        present = ~np.isnan(x)
        self.stats.missing_values += int((~present).sum())
        t, x = t[present], x[present]

        done: list[Window] = []
        if not len(t):
            return done
        before = np.concatenate([[self._last_t], t[:-1]])
        starts = np.flatnonzero(t - before > self.config["gol_maxim_s"])
        for segment in np.split(np.arange(len(t)), starts):
            if not len(segment):
                continue
            ts, xs = t[segment], x[segment]
            if segment[0] in starts and self._next_t is not None:
                self.stats.gaps += 1
                self._emit_gap()
                self._reset()
            if self._next_t is None:  # first sample, or the first after a gap
                self._next_t = float(ts[0])
                known_t, known_x = ts, xs
            else:
                known_t = np.concatenate([[self._last_t], ts])
                known_x = np.concatenate([[self._last_x], xs])
            count = int(np.floor((ts[-1] - self._next_t) * self.rate + 1e-9)) + 1
            if count > 0:
                grid_t = self._next_t + np.arange(count) / self.rate
                grid_x = np.interp(grid_t, known_t, known_x)
                self._next_t += count / self.rate
                done += self._process(grid_t, grid_x)
            self._last_t, self._last_x = float(ts[-1]), float(xs[-1])
        self._trim()
        return done

    def _emit_gap(self) -> None:
        self.out_t = np.append(self.out_t, self._last_t + 1 / self.rate)
        self.out_x = np.append(self.out_x, np.nan)  # break the plotted line

    def _despike(self, t: FloatArray, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Replace spikes by the median of the ``2k + 1`` samples around them.

        Return the samples that now have ``k`` neighbours on both sides.
        """
        k = HAMPEL_HALF_WINDOW
        data_t = np.concatenate([self._hampel_t, t])
        data = np.concatenate([self._hampel_x, x])
        self._hampel_t, self._hampel_x = data_t[-2 * k :], data[-2 * k :]
        if len(data) < 2 * k + 1:
            return np.empty(0), np.empty(0)
        windows = sliding_window_view(data, 2 * k + 1)
        median = np.median(windows, axis=1)
        mad = 1.4826 * np.median(np.abs(windows - median[:, None]), axis=1)
        center = data[k:-k]
        spikes = np.abs(center - median) > self.config["prag_impulsuri"] * mad
        self.stats.spikes += int(spikes.sum())
        return data_t[k:-k], np.where(spikes, median, center)

    def _normalize(self, y: FloatArray) -> FloatArray:
        keep = int(NORM_HISTORY_S * self.rate)
        self._history = np.concatenate([self._history, y])[-keep:]
        method = self.config["normalizare"]
        if method == "zscore":
            std = float(np.std(self._history))
            return (y - float(np.mean(self._history))) / (std or 1.0)
        if method == "minmax":
            low, high = float(np.min(self._history)), float(np.max(self._history))
            return (y - low) / ((high - low) or 1.0)
        return y

    def _process(self, t: FloatArray, x: FloatArray) -> list[Window]:
        t, y = self._despike(t, x)
        if not len(t):
            return []
        for step in self._filters:
            y = step(y)
        y = self._normalize(y)
        self.out_t = np.concatenate([self.out_t, t])
        self.out_x = np.concatenate([self.out_x, y])
        self._win_t = np.concatenate([self._win_t, t])
        self._win_x = np.concatenate([self._win_x, y])
        done: list[Window] = []
        while len(self._win_x) >= self.length:
            start, stop = float(self._win_t[0]), float(self._win_t[self.length - 1])
            label = self.labeler(start, stop) if self.labeler else ""
            if label is not None:
                values = features(self._win_x[: self.length], self.rate)
                done.append(Window(round(start, 3), label, values))
            self._win_t = self._win_t[self.step :]
            self._win_x = self._win_x[self.step :]
        self.stats.windows += len(done)
        self.windows = (self.windows + done)[-MAX_WINDOWS:]
        return done

    def _trim(self) -> None:
        """Keep only the last ``display_s`` seconds for display."""
        if len(self.raw_t):
            keep = self.raw_t >= self.raw_t[-1] - self.display_s
            self.raw_t, self.raw_x = self.raw_t[keep], self.raw_x[keep]
        if len(self.out_t):
            keep = self.out_t >= self.out_t[-1] - self.display_s
            self.out_t, self.out_x = self.out_t[keep], self.out_x[keep]
