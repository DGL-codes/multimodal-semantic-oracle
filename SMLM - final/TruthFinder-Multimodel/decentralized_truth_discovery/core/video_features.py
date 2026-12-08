"""Decode MP4 frames and build timestamped appearance and motion features."""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryFile

import numpy as np

from .audio_features import FrameSeries


GRAY_SIZE = 256
BLOCK_SIZE = 4
FEATURE_DIM = 3 * (GRAY_SIZE // BLOCK_SIZE) ** 2
ALIGNMENT_OFFSETS = (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5)


class VideoDataError(ValueError):
    """An individual video has no usable frames or timeline."""


def video_ffmpeg(executable=None):
    if executable is not None:
        return str(executable)
    if executable := shutil.which("ffmpeg"):
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install imageio-ffmpeg or pass the path to FFmpeg with --ffmpeg.") from exc


def decode_video(path, width, height, *, rgb=False, fps=None, ffmpeg=None, transform=None):
    """Read resized frames, or native PTS paired with one transformed value per frame."""
    path = Path(path)
    if not path.is_file():
        raise VideoDataError(f"Video file does not exist: {path}")
    pixel_format = "rgb24" if rgb else "gray"
    shape = (height, width, 3) if rgb else (height, width)
    frame_bytes = int(np.prod(shape))
    filters = [f"scale={width}:{height}:flags=area", f"format={pixel_format}"]
    if fps is None:
        filters.append("showinfo")
    else:
        filters[:0] = ["setpts=PTS-STARTPTS", f"fps={fps}"]
    command = [video_ffmpeg(ffmpeg), "-hide_banner", "-nostdin", "-nostats",
               "-loglevel", "info" if fps is None else "error", "-copyts", "-threads", "1",
               "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn", "-filter_threads", "1",
               "-vf", ",".join(filters), "-fps_mode", "passthrough", "-threads", "1",
               "-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"]
    frames = []
    # FFmpeg writes showinfo to stderr. A file keeps both streams draining independently.
    with TemporaryFile() as diagnostics:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=diagnostics) as process:
            try:
                while data := process.stdout.read(frame_bytes):
                    if len(data) != frame_bytes:
                        raise VideoDataError(f"Truncated decoded frame: {path}")
                    frame = np.frombuffer(data, np.uint8).reshape(shape)
                    frames.append(frame if transform is None else transform(frame))
            except BaseException:
                process.kill()
                raise
            status = process.wait()
        diagnostics.seek(0)
        log = diagnostics.read().decode("utf-8", errors="replace")
    if status or not frames:
        raise VideoDataError(f"Cannot decode video {path}: {log.strip()[-600:]}")
    values = np.stack(frames)
    if fps is not None:
        return values
    bases = set(re.findall(r"config in time_base:\s*(\d+)/(\d+)", log))
    pts = re.findall(r"\bn:\s*\d+\s+pts:\s*(-?\d+)", log)
    if len(bases) != 1 or len(pts) != len(values):
        raise VideoDataError(f"Cannot pair presentation timestamps with frames: {path}")
    numerator, denominator = map(int, bases.pop())
    if numerator <= 0 or denominator <= 0:
        raise VideoDataError(f"Invalid video time base: {path}")
    ticks, indices = np.unique(np.array(pts, dtype=np.int64), return_index=True)
    if len(ticks) < 2:
        raise VideoDataError(f"Video requires at least two distinct timestamps: {path}")
    times = (ticks - ticks[0]) * (numerator / denominator)
    return times, values if len(indices) == len(values) and np.all(np.diff(indices) > 0) else values[indices]


def frame_features(gray):
    """Signed forward differences, zero-padded at the right and bottom edges."""
    frame = gray.astype(np.float32) / 255.0
    maps = np.zeros((3, GRAY_SIZE, GRAY_SIZE), dtype=np.float32)
    maps[0] = frame
    maps[1, :, :-1] = frame[:, 1:] - frame[:, :-1]
    maps[2, :-1, :] = frame[1:, :] - frame[:-1, :]
    side = GRAY_SIZE // BLOCK_SIZE
    return maps.reshape(3, side, BLOCK_SIZE, side, BLOCK_SIZE).mean(axis=(2, 4)).ravel()


@dataclass(frozen=True)
class VideoFeatures:
    times: np.ndarray
    frames: np.ndarray

    @property
    def typical_interval(self):
        return float(np.median(np.diff(self.times)))

    def sample(self, interval):
        count = int(np.floor(self.times[-1] / interval + 1e-8)) + 1
        grid = np.arange(count) * interval
        typical = self.typical_interval
        tolerance = min(interval, typical) * 1e-8
        if count == len(self.times) and np.all(np.abs(grid - self.times) <= tolerance):
            return FrameSeries(self.frames), FrameSeries(np.diff(self.frames, axis=0) / interval)
        right = np.searchsorted(self.times, grid, side="left").clip(max=len(self.times) - 1)
        # Accept PTS coincidences at either endpoint despite floating-point conversion.
        left = (right - 1).clip(min=0)
        exact_right = np.abs(self.times[right] - grid) <= tolerance
        exact_left = np.abs(self.times[left] - grid) <= tolerance
        known = exact_right | exact_left
        gaps = self.times[right] - self.times[left]
        interpolate = (grid > self.times[left]) & (grid < self.times[right])
        interpolate &= (~known) & (gaps <= 2.5 * typical + tolerance)
        sampled = np.full((count, self.frames.shape[1]), np.nan, dtype=np.float32)
        sampled[known] = self.frames[np.where(exact_right, right, left)[known]]
        if interpolate.any():
            before, after = left[interpolate], right[interpolate]
            fraction = ((grid[interpolate] - self.times[before]) / gaps[interpolate]).astype(np.float32)[:, None]
            sampled[interpolate] = (1 - fraction) * self.frames[before] + fraction * self.frames[after]
        changes = np.diff(sampled, axis=0) / interval
        return FrameSeries(sampled), FrameSeries(changes)


class VideoExtractor:
    def __init__(self, ffmpeg=None):
        self.ffmpeg = ffmpeg

    def extract(self, path):
        # Grayscale differences and block averaging are linear, so F can be
        # interpolated directly without storing resized grayscale frames.
        times, frames = decode_video(path, GRAY_SIZE, GRAY_SIZE, ffmpeg=self.ffmpeg, transform=frame_features)
        return VideoFeatures(times, frames)
