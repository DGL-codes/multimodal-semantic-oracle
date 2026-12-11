"""Select original MP4s and score video consistency using common batch reputation."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .audio_features import overlap
from ...core.multimodal_data import REPORT_COLUMNS
from ..multimodal_support import support_matrix
from .video_features import ALIGNMENT_OFFSETS, VideoDataError, VideoExtractor



def _valid_rows(values):
    # Missing video samples are represented by a full row of NaNs.
    return np.isfinite(values[:, 0])


def _common_scales(series, weights, weighted_median):
    scales = []
    for channel in zip(*series):
        spreads, available = [], []
        for samples, weight in zip(channel, weights):
            valid = _valid_rows(samples.values)
            if valid.any():
                values = samples.values if valid.all() else samples.values[valid]
                low, high = np.quantile(values, (0.10, 0.90), axis=0)
                spreads.append(float(np.median(high - low)))
                available.append(weight)
        median = weighted_median(np.array(spreads), np.array(available)) if spreads else 0.0
        scales.append(median if median > 0 else 1.0)
    return scales


def _best_offset(left, right):
    """Compare left[k] with right[k+delta] using only common picture frames."""
    best, lowest = 0, np.inf
    for delta in ALIGNMENT_OFFSETS:
        a, b = overlap(left, right.move(-delta))
        valid = _valid_rows(a) & _valid_rows(b)
        if not valid.any():
            continue
        if not valid.all():
            a, b = a[valid], b[valid]
        error = cv2.norm(a, b, cv2.NORM_L2SQR) / a.size
        if error < lowest:
            best, lowest = delta, error
            if lowest == 0:
                break
    return best


def _coverage(left, right):
    a, b = overlap(left, right)
    shared = (_valid_rows(a) & _valid_rows(b)).sum()
    union = _valid_rows(left.values).sum() + _valid_rows(right.values).sum() - shared
    return float(shared / union) if union else 0.0


def _feature_similarity(left, right, scale, interval):
    a, b = overlap(left, right)
    valid = _valid_rows(a) & _valid_rows(b)
    if not valid.any():
        return 0.0
    if not valid.all():
        a, b = a[valid], b[valid]
    diff = a - b
    squared_error = np.einsum("ij,ij->i", diff, diff, dtype=np.float64) / diff.shape[1]
    # The segment clock starts at the overlap of the aligned timelines.
    # Keep gaps on that clock and keep any final nonempty partial segment.
    segment = np.floor(np.flatnonzero(valid) * interval + 1e-9).astype(int)
    starts = np.r_[0, np.flatnonzero(np.diff(segment)) + 1]
    means = np.add.reduceat(squared_error, starts) / np.diff(np.r_[starts, len(squared_error)])
    top_count = (len(means) + 4) // 5
    local = np.partition(means, -top_count)[-top_count:].mean()
    error = (0.5 * squared_error.mean() + 0.5 * local) / scale**2
    return float(np.exp(-0.5 * error))


def _similarities(left, right, scales, interval):
    coverage = _coverage(left[0], right[0])
    if not coverage:
        return 0.0, 0.0
    return tuple(coverage * _feature_similarity(a, b, scale, interval)
                 for a, b, scale in zip(left, right, scales))


class VideoAggregator:
    feature_error = VideoDataError

    def __init__(self, *, extractor=None, base_dir=None, ffmpeg=None):
        self.extractor = extractor if extractor is not None else VideoExtractor(ffmpeg)
        self.base_dir = Path(base_dir or ".").resolve()

    @staticmethod
    def normalize_frame(frame):
        if frame is None or frame.empty:
            return pd.DataFrame(columns=REPORT_COLUMNS)
        out = frame.copy().reset_index(drop=True)
        for key in ("website", "object", "fact"):
            if key not in out or out[key].isna().any():
                raise ValueError(f"Video reports require nonmissing {key} values.")
            out[key] = out[key].astype(str)
        if "batch_index" not in out:
            out["batch_index"] = 0
        if out.duplicated(["website", "object"]).any():
            raise ValueError("Only one video per source and object is allowed in a batch.")
        return out[REPORT_COLUMNS]

    def build_affinities(self, frame, reliabilities, weighted_median):
        for object_id, candidates, pairs, errors in self.build_pairwise(frame, reliabilities, weighted_median):
            yield object_id, candidates, support_matrix(len(candidates), pairs, self._mix), errors

    @staticmethod
    def _mix(appearance, motion):
        return 0.5 * (appearance + motion)

    def extract_candidate(self, path):
        return self.extractor.extract(path)

    def build_pairwise(self, frame, reliabilities, weighted_median):
        frame = self.normalize_frame(frame)
        for object_id, group in frame.groupby("object", sort=True):
            candidates, native, errors = [], [], []
            for row in group.sort_values("website", kind="stable").itertuples():
                path = (self.base_dir / row.fact).resolve()
                try:
                    native.append(self.extract_candidate(path))
                except VideoDataError as exc:
                    errors.append({"agent": row.website, "error": str(exc)})
                    continue
                candidates.append((row.website, str(path)))
            pairs = self.compare_features([source for source, _ in candidates], native, reliabilities, weighted_median)
            yield str(object_id), candidates, pairs, errors

    def compare_features(self, sources, native, reliabilities, weighted_median):
        count = len(sources)
        if count < 2:
            return []

        weights = np.array([reliabilities[source] for source in sources], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("SenteTruth requires finite, nonnegative source reputations.")
        interval = weighted_median(np.array([video.typical_interval for video in native]), weights)
        # Release each native timeline as soon as it is sampled.
        series = [native.pop(0).sample(interval) for _ in sources]
        scales = _common_scales(series, weights, weighted_median)
        pairs = []
        for i in range(count):
            for j in range(i + 1, count):
                delta = _best_offset(series[i][0], series[j][0])
                shifted = tuple(feature.move(-delta) for feature in series[j])
                appearance, motion = _similarities(series[i], shifted, scales, interval)
                pairs.append((i, j, (appearance, motion)))
        return pairs
