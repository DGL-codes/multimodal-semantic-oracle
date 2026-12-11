"""Stage the existing media truth-discovery calculations for external tool calls."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from decentralized_truth_discovery.core import audio_recordings as audio
from decentralized_truth_discovery.core.chart_tables import ChartDataError, align_chart_tables, compare_aligned


@dataclass(frozen=True)
class Candidate:
    id: int
    source: str
    object_id: str
    path: Path


@dataclass(frozen=True)
class ExtractedCandidate:
    report: Candidate
    modality: str
    feature: object = None
    error: str | None = None


@dataclass
class ImageEvidence:
    aggregator: object
    aligned: object
    visual: np.ndarray
    weighted_median: object

    @classmethod
    def prepare(cls, aggregator, features, weights, weighted_median):
        vectors, tables = zip(*features)
        aligned = align_chart_tables(tables, weights, weighted_median, aggregator.grid_points)
        vectors = np.stack(vectors)
        return cls(aggregator, aligned, np.clip(vectors @ vectors.T, 0.0, 1.0), weighted_median)

    def compare(self, index, values):
        numeric, structure, _ = compare_aligned(
            self.aligned.values[index], values, self.aligned.groups,
            scales=self.aligned.scales, trend_scales=self.aligned.trend_scales,
        )
        return numeric, structure

    def pair(self, i, j):
        return self.visual[i, j], *self.compare(i, self.aligned.values[j])

    def mix(self, components):
        return self.aggregator._mix(*components)

    def consensus(self, winner, weights):
        reference = np.full(self.aligned.values.shape[1], np.nan)
        for column, values in enumerate(self.aligned.values.T):
            observed = np.isfinite(values)
            if observed.sum() >= 2:
                reference[column] = self.weighted_median(values[observed], weights[observed])
        return reference

    def consistency(self, index, winner, reference):
        return image_consistency(self.aggregator, *self.source_comparison(index, winner, reference))

    def source_comparison(self, index, winner, reference):
        return (self.aligned.values[index], reference, self.aligned.groups, self.aligned.scales,
                self.aligned.trend_scales, self.visual[index, winner])


def image_consistency(aggregator, values, reference, groups, scales, trend_scales, visual):
    numeric, structure, _ = compare_aligned(values, reference, groups, scales=scales, trend_scales=trend_scales)
    return float(np.clip(aggregator._mix(visual, numeric, structure), 0, 1))


def compare_temporal(left, right, scales, interval, is_audio):
    if is_audio:
        return audio._similarities(left, right, scales)

    from decentralized_truth_discovery.core import video_recordings as video

    return video._similarities(left, right, scales, interval)


def mix_temporal(components, is_audio):
    if is_audio:
        return audio.WEIGHTS @ components
    return 0.5 * (components[0] + components[1])


def temporal_consistency(values, reference, scales, interval, embedding):
    is_audio = embedding is not None
    components = compare_temporal(values, reference, scales, interval, is_audio)
    if is_audio:
        return float(np.clip(mix_temporal((embedding, *components), True), 0, 1))
    return float(mix_temporal(components, False))


@dataclass
class TemporalEvidence:
    series: list
    scales: list
    offsets: np.ndarray
    embedding: np.ndarray | None = None
    interval: float | None = None

    @classmethod
    def prepare(cls, modality, features, weights, weighted_median):
        offsets = np.zeros((len(features), len(features)), dtype=int)
        if modality == "audio":
            series = [feature.series for feature in features]
            vectors = np.stack([feature.embedding for feature in features])
            return cls(series, audio.common_scales(series, weights), offsets,
                       embedding=np.clip(vectors @ vectors.T, 0, 1))

        from decentralized_truth_discovery.core import video_recordings as video

        interval = weighted_median(np.array([feature.typical_interval for feature in features]), weights)
        # Release native timelines as they are sampled, as in VideoAggregator.
        series = [features.pop(0).sample(interval) for _ in range(len(features))]
        return cls(series, video._common_scales(series, weights, weighted_median), offsets, interval=interval)

    def compare(self, left, right):
        return compare_temporal(left, right, self.scales, self.interval, self.embedding is not None)

    def pair(self, i, j):
        if self.embedding is not None:
            best_offset = audio.best_offset
        else:
            from decentralized_truth_discovery.core import video_recordings as video

            best_offset = video._best_offset
        left, right = self.series[i], self.series[j]
        delta = best_offset(left[0], right[0])
        self.offsets[i, j], self.offsets[j, i] = delta, -delta
        return self.components(self.compare(left, tuple(x.move(-delta) for x in right)), i, j)

    def components(self, scores, i, j):
        if self.embedding is not None:
            return float(self.embedding[i, j]), *scores
        return scores

    def mix(self, components):
        return mix_temporal(components, self.embedding is not None)

    def consensus(self, winner, weights):
        aligned = [tuple(x.move(-delta) for x in features)
                   for features, delta in zip(self.series, self.offsets[winner])]
        reference = audio._consensus(aligned, self.series[winner], weights,
                                     block_frames=64 if self.embedding is not None else 4)
        return aligned, reference

    def consistency(self, index, winner, consensus):
        return temporal_consistency(*self.source_comparison(index, winner, consensus))

    def source_comparison(self, index, winner, consensus):
        aligned, reference = consensus
        embedding = float(self.embedding[index, winner]) if self.embedding is not None else None
        return aligned[index], reference, self.scales, self.interval, embedding


@dataclass
class PreparedGroup:
    key: tuple[str, str]
    candidates: list[Candidate]
    errors: list[dict]
    weights: np.ndarray
    evidence: ImageEvidence | TemporalEvidence | None
    pairs: dict


@dataclass
class ConsensusGroup:
    prepared: PreparedGroup
    winner: int | None
    votes: np.ndarray | None = None
    reference: object = None
    source_inputs: dict | None = None

    @property
    def selected(self):
        if self.winner is None:
            return None
        return self.prepared.candidates[self.winner]


class MediaTools:
    def __init__(self, finder):
        self.finder = finder

    def _extractor(self, modality):
        if modality == "image":
            return self.finder._image_aggregator.extractor, ChartDataError
        if modality == "audio":
            if self.finder._audio_aggregator is None:
                self.finder._audio_aggregator = audio.AudioAggregator(**self.finder._audio_options)
            return self.finder._audio_aggregator.extractor, audio.AudioDataError

        from decentralized_truth_discovery.core import video_recordings as video

        if self.finder._video_aggregator is None:
            self.finder._video_aggregator = video.VideoAggregator(**self.finder._video_options)
        return self.finder._video_aggregator.extractor, video.VideoDataError

    def tool1(self, routed):
        """Extract features for the candidates of one source."""
        for report, modality in routed:
            extractor, data_error = self._extractor(modality)
            try:
                if modality == "image" and not report.path.is_file():
                    raise ChartDataError(f"Image file does not exist: {report.path}")
                feature = extractor.extract(report.path)
                if modality == "image":
                    vector = np.asarray(feature.vector, dtype=float)
                    norm = np.linalg.norm(vector)
                    if vector.ndim != 1 or not np.isfinite(norm) or norm <= 1e-12:
                        raise ChartDataError("Invalid image embedding.")
                    feature = vector / (norm + 1e-8), self.finder._image_aggregator._table(feature)
            except data_error as exc:
                yield ExtractedCandidate(report, modality, error=str(exc))
            else:
                yield ExtractedCandidate(report, modality, feature)

    @staticmethod
    def ordered_groups(groups):
        return sorted(groups.items())

    def tool2(self, groups, reputations):
        """Align features, compare candidates, select originals and build consensus."""
        results = []
        for key, items in groups:
            modality = key[1]
            candidates, features, errors = [], [], []
            for item in sorted(items, key=lambda item: item.report.source):
                report = item.report
                if item.error is not None:
                    errors.append({"source_id": report.source, "candidate_id": report.id, "error": item.error})
                    continue
                candidates.append(report)
                features.append(item.feature)
            # Keep native features in one list so video sampling can release them.
            items.clear()

            weights = np.array([reputations[item.source] for item in candidates], dtype=float)
            evidence, pairs = None, {}
            if len(candidates) >= 2 or (candidates and modality == "image"):
                self._validate_weights(modality, weights)
                median = self.finder._weighted_median
                if modality == "image":
                    evidence = ImageEvidence.prepare(self.finder._image_aggregator, features, weights, median)
                else:
                    evidence = TemporalEvidence.prepare(modality, features, weights, median)
                pairs = {(i, j): evidence.pair(i, j) for i in range(len(candidates))
                         for j in range(i + 1, len(candidates))}
            group = PreparedGroup(key, candidates, errors, weights, evidence, pairs)
            count = len(group.candidates)
            if count <= 1:
                results.append(ConsensusGroup(group, 0 if count else None))
                continue

            support = np.zeros((count, count))
            for (i, j), components in group.pairs.items():
                support[i, j] = support[j, i] = group.evidence.mix(components)
            weights = group.weights
            peer_weights = weights.sum() - weights
            votes = np.divide(support @ weights, peer_weights, out=np.zeros(count), where=peer_weights > 0)
            winner = max(range(count), key=lambda i: (votes[i], weights[i], -i))
            reference = group.evidence.consensus(winner, weights)
            results.append(ConsensusGroup(group, winner, votes, reference))
        return results

    @staticmethod
    def _validate_weights(modality, weights):
        valid = np.isfinite(weights).all()
        if modality == "image":
            valid = valid and (weights >= 0).all() and weights.sum() > 0
        else:
            valid = valid and (weights > 0).all()
        if not valid:
            raise ValueError(f"Invalid source reputations for {modality} voting.")

    @staticmethod
    def tool3(groups, source):
        """Compute this source's evidence against the group's shared consensus."""
        scores = {}
        for group in groups:
            if group.votes is None:
                continue
            for i, report in enumerate(group.prepared.candidates):
                if report.source == source:
                    scores[group.prepared.key] = group.prepared.evidence.consistency(
                        i, group.winner, group.reference,
                    )
                    break
        return scores

    def update_reputations(self, scores_by_source):
        """Commit one Beta update per source after every Tool 3 call succeeds."""
        channels = {modality: {} for modality in ("image", "audio", "video")}
        for source, scores in scores_by_source.items():
            for (object_id, modality), score in scores.items():
                channels[modality].setdefault(source, {})[object_id] = score
        previous = {source: state.copy() for source, state in self.finder.source_state.items()}
        try:
            self.finder._update_reliability(list(scores_by_source), {}, {}, cons_img=channels["image"],
                                            cons_audio=channels["audio"], cons_video=channels["video"])
        except Exception:
            self.finder.source_state = previous
            raise

    @staticmethod
    def source_inputs(groups):
        inputs = {}
        for group in groups:
            if group.votes is None:
                continue
            prepared = group.prepared
            for index, report in enumerate(prepared.candidates):
                comparison = prepared.evidence.source_comparison(index, group.winner, group.reference)
                inputs.setdefault(report.source, {})[prepared.key] = comparison
        return inputs

    def score_source(self, source, comparisons, previous):
        if previous is not None:
            self.finder.source_state[source] = previous.copy()
        scores = {}
        for key, comparison in comparisons.items():
            if key[1] == "image":
                scores[key] = image_consistency(self.finder._image_aggregator, *comparison)
            else:
                scores[key] = temporal_consistency(*comparison)
        self.update_reputations({source: scores})
        return scores, self.finder.get_reliability(source)
