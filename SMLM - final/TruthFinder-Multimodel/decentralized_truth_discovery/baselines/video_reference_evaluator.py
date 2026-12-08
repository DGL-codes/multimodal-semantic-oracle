"""Independent RGB reference evaluation for one selected MP4."""
import cv2
import numpy as np

from ..core.audio_features import FrameSeries, overlap
from ..core.video_features import ALIGNMENT_OFFSETS, VideoDataError, decode_video


VIDEO_THRESHOLD = 0.040
MIN_OVERLAP_FRAMES = 245
EVALUATION_FPS = 25
EVALUATION_WIDTH, EVALUATION_HEIGHT = 480, 384


def _aligned_frames(candidate, target):
    left = FrameSeries(candidate.reshape(len(candidate), -1))
    right = FrameSeries(target.reshape(len(target), -1))
    best = None
    for delta in ALIGNMENT_OFFSETS:
        x, y = overlap(left, right.move(-delta))
        if len(x):
            # The factor 255^2 is constant across offsets.
            error = cv2.norm(x, y, cv2.NORM_L2SQR) / x.size
            rank = (error, -len(x), abs(delta), delta)
            if best is None or rank < best:
                best = rank
    delta = best[-1]
    return delta, overlap(FrameSeries(candidate), FrameSeries(target, -delta))


def score_video_selection(selected, reference, *, ffmpeg=None):
    """Re-read both files and measure P95 of maximum quadrant RGB RMSE."""
    report = {"correct": 0, "p95_rgb_rmse": None, "overlap_frames": 0,
              "alignment_offset_frames": None, "error": None}
    if selected is None:
        return dict(report, error="No selection.")
    options = dict(rgb=True, fps=EVALUATION_FPS, ffmpeg=ffmpeg)
    try:
        target = decode_video(reference, EVALUATION_WIDTH, EVALUATION_HEIGHT, **options)
    except VideoDataError as exc:
        raise ValueError(f"Invalid clean reference MP4: {reference}") from exc
    try:
        candidate = decode_video(selected, EVALUATION_WIDTH, EVALUATION_HEIGHT, **options)
    except VideoDataError as exc:
        return dict(report, error=str(exc))
    delta, (candidate, target) = _aligned_frames(candidate, target)
    report.update(alignment_offset_frames=delta, overlap_frames=len(candidate))
    half_h, half_w = EVALUATION_HEIGHT // 2, EVALUATION_WIDTH // 2
    quadrants = [(slice(row, row + half_h), slice(col, col + half_w))
                 for row in (0, half_h) for col in (0, half_w)]
    quadrant_size = half_h * half_w * 3
    errors = [np.sqrt(max(cv2.norm(x[rows, cols], y[rows, cols], cv2.NORM_L2SQR)
                          for rows, cols in quadrants) / quadrant_size) / 255.0
              for x, y in zip(candidate, target)]
    error = float(np.quantile(errors, 0.95))
    return dict(report, p95_rgb_rmse=error,
                correct=int(len(candidate) >= MIN_OVERLAP_FRAMES and error <= VIDEO_THRESHOLD))
