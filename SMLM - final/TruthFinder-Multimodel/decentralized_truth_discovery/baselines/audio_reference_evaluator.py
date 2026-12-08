"""Independent reference-WAV evaluator used by all audio selection methods."""
from pathlib import Path

import numpy as np

from ..core.audio_features import AudioDataError, FrameSeries, best_offset, log_mel, overlap, preprocess_audio


AUDIO_THRESHOLD_DB = 1.5


def score_audio_selection(selected, reference):
    if selected is None:
        return {"correct": 0, "p95_error_db": None, "alignment_offset_frames": None, "error": "No selection."}
    # Re-read both WAVs; the experiment passes only the paths to this evaluator.
    try:
        target = FrameSeries(log_mel(preprocess_audio(Path(reference), strict=True)))
    except AudioDataError as exc:
        raise ValueError(f"Invalid clean reference WAV: {reference}") from exc
    try:
        candidate = FrameSeries(log_mel(preprocess_audio(Path(selected), strict=True)))
    except AudioDataError as exc:
        return {"correct": 0, "p95_error_db": None, "alignment_offset_frames": None, "error": str(exc)}
    delta = best_offset(target, candidate)
    actual, observed = overlap(target, candidate.move(-delta))
    rmses = np.sqrt(np.mean((actual - observed) ** 2, axis=1))
    error = float(np.quantile(rmses, 0.95))
    return {
        "correct": int(error <= AUDIO_THRESHOLD_DB), "p95_error_db": error,
        "alignment_offset_frames": delta, "error": None,
    }
