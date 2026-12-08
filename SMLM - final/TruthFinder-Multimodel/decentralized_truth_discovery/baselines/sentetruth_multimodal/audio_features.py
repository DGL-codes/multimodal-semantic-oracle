"""Deterministic waveform, log-Mel, and time alignment operations."""
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
import wave

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import resample_poly
from scipy.signal.windows import hann


SAMPLE_RATE = 16000
HOP = 160
LONG_WINDOW = 1024
LONG_BANDS = 128
RMS_TARGET = 0.1
MIN_RMS = 1e-5
EPS = 1e-8
MEL_EPS = 1e-10
ALIGNMENT_OFFSETS = (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5)


class AudioDataError(ValueError):
    """An individual WAV cannot provide valid evidence."""


def read_audio(path, *, strict=False):
    """Decode PCM WAV to a mono 16 kHz waveform. Strict mode enforces MIMII format."""
    try:
        with wave.open(str(path), "rb") as source:
            channels, width, rate, count = source.getparams()[:4]
            data = source.readframes(count)
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioDataError(f"Cannot decode WAV: {path}: {exc}") from exc
    if strict and (channels, width, rate, count) != (1, 2, SAMPLE_RATE, 10 * SAMPLE_RATE):
        raise AudioDataError(f"Expected a 10-second mono 16 kHz PCM16 WAV: {path}")
    if channels < 1 or rate < 1 or width not in (1, 2, 3, 4) or len(data) != width * channels * count:
        raise AudioDataError(f"Invalid PCM WAV: {path}")
    if width == 1:
        samples = np.frombuffer(data, dtype=np.uint8).astype(np.float64) - 128
    elif width == 3:
        bytes_ = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        samples = (bytes_[:, 0] | (bytes_[:, 1] << 8) | (bytes_[:, 2] << 16))
        samples = (samples ^ (1 << 23)) - (1 << 23)
    else:
        samples = np.frombuffer(data, dtype=f"<i{width}")
    x = samples.reshape(count, channels).mean(axis=1, dtype=np.float64) / (1 << (8 * width - 1))
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // divisor, rate // divisor)
    return x


def preprocess_audio(path, *, strict=False):
    x = read_audio(path, strict=strict)
    if x.size < LONG_WINDOW + 22 * HOP:
        raise AudioDataError(f"WAV is too short for temporal features: {path}")
    x -= x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    if rms < MIN_RMS:
        raise AudioDataError(f"WAV is near silent: {path}")
    return x * (RMS_TARGET / (rms + EPS))


@lru_cache(maxsize=2)
def _mel_weights(window, bands):
    # Slaney spacing is linear below 1 kHz and logarithmic above it.
    step = 200 / 3
    log_step = np.log(6.4) / 27
    mel = np.linspace(0, 15 + np.log((SAMPLE_RATE / 2) / 1000) / log_step, bands + 2)
    edges = np.where(mel < 15, step * mel, 1000 * np.exp(log_step * (mel - 15)))
    freq = rfftfreq(window, 1 / SAMPLE_RATE)[:, None]
    rise = (freq - edges[:-2]) / (edges[1:-1] - edges[:-2])
    fall = (edges[2:] - freq) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(rise, fall)) * (2 / (edges[2:] - edges[:-2]))


def log_mel(x, window=LONG_WINDOW, bands=LONG_BANDS):
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::HOP]
    power = np.abs(rfft(frames * hann(window, sym=False), axis=-1)) ** 2
    return 10 * np.log10(power @ _mel_weights(window, bands) + MEL_EPS)


@dataclass(frozen=True)
class FrameSeries:
    values: np.ndarray
    first: int = 0

    @property
    def stop(self):
        return self.first + len(self.values)

    def move(self, offset):
        return FrameSeries(self.values, self.first + offset)


def temporal_series(long, short):
    smooth = (long[:-2] + long[1:-1] + long[2:]) / 3
    return (
        FrameSeries(long),
        FrameSeries(smooth[5:] - smooth[:-5], 1),
        FrameSeries(smooth[20:] - smooth[:-20], 1),
        FrameSeries(np.maximum(0, short[1:] - short[:-1]).mean(axis=1, keepdims=True), 1),
    )


def overlap(left, right):
    first = max(left.first, right.first)
    stop = min(left.stop, right.stop)
    if stop <= first:
        return left.values[:0], right.values[:0]
    return (
        left.values[first - left.first:stop - left.first],
        right.values[first - right.first:stop - right.first],
    )


def _alignment_error(left, right, delta):
    a, b = overlap(left, right.move(-delta))
    if len(a) == 0:
        return np.inf
    diff = a - b
    return float(np.einsum("ij,ij->", diff, diff) / diff.size)


def best_offset(left, right):
    """Use left at t and right at t+delta. Exact ties favor smaller absolute offsets."""
    return min(ALIGNMENT_OFFSETS, key=lambda delta: _alignment_error(left, right, delta))
