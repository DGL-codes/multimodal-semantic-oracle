"""BEATs, spectral, and temporal consensus for WAV reports."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .audio_features import (
    AudioDataError, EPS, FrameSeries, best_offset, log_mel, overlap, preprocess_audio, temporal_series,
)
from .multimodal_data import REPORT_COLUMNS


WEIGHTS = np.array((0.3, 0.4, 0.3))
SEGMENT_FRAMES = 50
DIAGNOSTICS = (
    "selection_score", "embedding_consistency", "spectral_consistency",
    "temporal_consistency", "object_consistency_score", "alignment_offset_frames",
)


@dataclass(frozen=True)
class AudioFeatures:
    embedding: np.ndarray
    series: tuple[FrameSeries, ...]


class BeatsAudioExtractor:
    def __init__(self, checkpoint=None, device=None):
        self.checkpoint = Path(checkpoint) if checkpoint else (
            Path(__file__).resolve().parents[3] / "audio-models" / "BEATs_iter3_plus_AS2M.pt"
        )
        self.device = device
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"BEATs checkpoint not found: {self.checkpoint}")
        import torch
        from .beats.BEATs import BEATs, BEATsConfig

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        cfg = BEATsConfig(checkpoint["cfg"])
        if cfg.finetuned_model:
            raise ValueError("Expected a pretrained BEATs encoder checkpoint, without a classification head.")
        model = BEATs(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        self.model = model.to(device).eval()
        self.device = device

    def embedding(self, path, x):
        self._load()
        import torch

        waveform = torch.as_tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            tokens, padding = self.model.extract_features(waveform)
            valid = tokens[0] if padding is None else tokens[0, ~padding[0]]
            vector = valid.mean(dim=0).float().cpu().numpy()
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= EPS:
            raise AudioDataError("BEATs produced no usable embedding.")
        return vector / (norm + EPS)

    def extract(self, path):
        x = preprocess_audio(path)
        return AudioFeatures(self.embedding(path, x), temporal_series(log_mel(x), log_mel(x, 512, 64)))


def _median_grid(values, weights, minimum=2):
    """First value whose cumulative weight reaches half, matching the image module."""
    values = np.asarray(values)
    observed = np.isfinite(values) & (weights[:, None] > 0)
    ranked = np.argsort(np.where(observed, values, np.inf), axis=0, kind="stable")
    weight_grid = np.where(observed, weights[:, None], 0.0)
    cumulative = np.cumsum(np.take_along_axis(weight_grid, ranked, axis=0), axis=0)
    middle = (cumulative >= cumulative[-1:] / 2).argmax(axis=0, keepdims=True)
    winning = np.take_along_axis(ranked, middle, axis=0)
    median = np.take_along_axis(values, winning, axis=0)[0]
    median[observed.sum(axis=0) < minimum] = np.nan
    return median


def common_scales(series_by_candidate, weights):
    result = []
    for channel in zip(*series_by_candidate):
        spreads = []
        for series in channel:
            lower, upper = np.quantile(series.values, (0.10, 0.90), axis=0)
            spreads.append(upper - lower)
        medians = _median_grid(spreads, weights, minimum=1)
        result.append(np.where(medians > 0, medians, 1.0))
    return result


def _summarize_error(errors):
    valid = np.flatnonzero(np.isfinite(errors))
    if not len(valid):
        return np.inf
    # Segment by frame positions, retaining missing positions inside the overlap.
    errors = errors[valid[0]:valid[-1] + 1]
    starts = np.arange(0, len(errors), SEGMENT_FRAMES)
    if len(starts) > 1 and len(errors) % SEGMENT_FRAMES:
        starts = starts[:-1]
    mask = np.isfinite(errors)
    sums = np.add.reduceat(np.where(mask, errors, 0), starts)
    counts = np.add.reduceat(mask.astype(int), starts)
    nonempty = counts > 0
    means = sums[nonempty] / counts[nonempty]
    top_count = (len(means) + 4) // 5  # ceil(0.2 * G)
    local = np.partition(means, -top_count)[-top_count:].mean()
    return float(0.5 * sums.sum() / counts.sum() + 0.5 * local)


def _coverage(left, right):
    a, b = overlap(left, right)
    shared = (np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)).sum()
    union = np.isfinite(left.values).all(axis=1).sum() + np.isfinite(right.values).all(axis=1).sum() - shared
    return float(shared / union) if union else 0.0


def _similarities(left, right, scales):
    q = _coverage(left[0], right[0])
    if q == 0:
        return 0.0, 0.0
    scores = []
    for a, b, scale in zip(left, right, scales):
        x, y = overlap(a, b)
        diff = (x - y) / scale
        errors = np.einsum("ij,ij->i", diff, diff) / diff.shape[1]
        scores.append(q * np.exp(-0.5 * _summarize_error(errors)))
    return scores[0], float(np.mean(scores[1:]))


def _consensus(aligned, anchor, weights, *, block_frames=64):
    consensus = []
    for channel, grid in enumerate(anchor):
        output = np.empty_like(grid.values)
        # Bound working memory for the per-cell sort on long recordings.
        for start in range(0, len(output), block_frames):
            block = output[start:start + block_frames]
            first = grid.first + start
            stop = first + len(block)
            values = np.full((len(aligned), *block.shape), np.nan)
            for i, features in enumerate(aligned):
                series = features[channel]
                lo, hi = max(first, series.first), min(stop, series.stop)
                if hi > lo:
                    values[i, lo - first:hi - first] = series.values[lo - series.first:hi - series.first]
            block[:] = _median_grid(values.reshape(len(aligned), -1), weights).reshape(block.shape)
        consensus.append(FrameSeries(output, grid.first))
    return consensus


class AudioAggregator:
    def __init__(self, *, extractor=None, base_dir=None, checkpoint=None, device=None):
        self.extractor = extractor if extractor is not None else BeatsAudioExtractor(checkpoint, device)
        self.base_dir = Path(base_dir or ".").resolve()

    @staticmethod
    def normalize_frame(frame):
        if frame is None or frame.empty:
            return pd.DataFrame(columns=REPORT_COLUMNS)
        out = frame.copy().reset_index(drop=True)
        for key in ("website", "object", "fact"):
            if key not in out or out[key].isna().any():
                raise ValueError(f"Audio reports require nonmissing {key} values.")
            out[key] = out[key].astype(str)
        if "batch_index" not in out:
            out["batch_index"] = 0
        if out.duplicated(["website", "object"]).any():
            raise ValueError("Only one audio per source and object is allowed in a batch.")
        return out[REPORT_COLUMNS]

    def run(self, frame, reliabilities):
        out = frame.copy()
        out["audio_status"] = None
        out["audio_error"] = None
        for column in DIAGNOSTICS:
            out[column] = np.nan
        truths, consistency = {}, {}
        for object_id, group in out.groupby("object", sort=True):
            candidates = []
            for index, row in group.sort_values("website", kind="stable").iterrows():
                path = (self.base_dir / row["fact"]).resolve()
                try:
                    features = self.extractor.extract(path)
                except AudioDataError as exc:
                    out.at[index, "audio_status"] = "invalid"
                    out.at[index, "audio_error"] = str(exc)
                    continue
                out.at[index, "fact"] = str(path)
                out.at[index, "audio_status"] = "ok"
                candidates.append((index, row["website"], str(path), features))
            if not candidates:
                continue
            if len(candidates) == 1:
                index, _, path, _ = candidates[0]
                truths[object_id] = path
                out.at[index, "audio_status"] = "insufficient_sources"
                continue

            weights = np.array([reliabilities[candidate[1]] for candidate in candidates])
            if not np.isfinite(weights).all() or (weights <= 0).any():
                raise ValueError("Audio voting requires finite positive source reliabilities.")
            series = [candidate[3].series for candidate in candidates]
            scales = common_scales(series, weights)
            vectors = np.stack([candidate[3].embedding for candidate in candidates])
            embedding_similarity = np.clip(vectors @ vectors.T, 0, 1)
            count = len(candidates)
            offsets = np.zeros((count, count), dtype=int)
            affinity = np.zeros((count, count))
            for i in range(count):
                for j in range(i + 1, count):
                    delta = best_offset(series[i][0], series[j][0])
                    offsets[i, j], offsets[j, i] = delta, -delta
                    shifted = tuple(x.move(-delta) for x in series[j])
                    spectral, temporal = _similarities(series[i], shifted, scales)
                    affinity[i, j] = affinity[j, i] = WEIGHTS @ (embedding_similarity[i, j], spectral, temporal)
            votes = (affinity @ weights) / (weights.sum() - weights)
            winner = max(range(count), key=lambda i: (votes[i], weights[i], -i))
            truths[object_id] = candidates[winner][2]
            aligned = [tuple(x.move(-delta) for x in features) for features, delta in zip(series, offsets[winner])]
            reference = _consensus(aligned, series[winner], weights)
            for i, (index, source, _, _) in enumerate(candidates):
                spectral, temporal = _similarities(aligned[i], reference, scales)
                embedding = float(embedding_similarity[i, winner])
                score = float(np.clip(WEIGHTS @ (embedding, spectral, temporal), 0, 1))
                consistency.setdefault(source, {})[object_id] = score
                out.loc[index, list(DIAGNOSTICS)] = (
                    votes[i], embedding, spectral, temporal, score, offsets[winner, i],
                )
        return out, truths, consistency
