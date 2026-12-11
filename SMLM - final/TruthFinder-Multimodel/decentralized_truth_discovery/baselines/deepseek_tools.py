"""Stage the baseline algorithms for the DeepSeek agent workflow."""

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..examples.deepseek_media_tools import Candidate, ConsensusGroup, ExtractedCandidate
from ..core.equilibrium_truth_finder import _SourceHistory
from .equilibrium_multimodal.selector import EquilibriumSelector, weighted_median as eqo_median
from .multimodal_support import support_matrix
from .sentetruth_multimodal.selector import (
    SenteTruthSelector, select_from_affinity, weighted_median as sente_median,
)


@dataclass
class PreparedGroup:
    key: tuple[str, str]
    reports: list[Candidate]
    candidates: list[Candidate]
    pairs: list
    errors: list[dict]
    mix: Callable


class BaselineTools:
    def __init__(self, frontend_for):
        self.frontend_for = frontend_for

    def tool1(self, routed):
        """Extract features for the candidates of one source."""
        for report, modality in routed:
            frontend = self.frontend_for(modality)
            try:
                feature = frontend.extract_candidate(report.path)
            except frontend.feature_error as exc:
                yield ExtractedCandidate(report, modality, error=str(exc))
            else:
                yield ExtractedCandidate(report, modality, feature)

    @staticmethod
    def ordered_groups(groups):
        # Candidate IDs preserve manifest order across the independent agent calls.
        return sorted(groups.items(), key=lambda entry: min(item.report.id for item in entry[1]))

    def tool2(self, groups, reputations):
        """Compare extracted features and select using the baseline's consensus evidence."""
        prepared = []
        for key, items in groups:
            frontend = self.frontend_for(key[1])
            reports = sorted((item.report for item in items), key=lambda report: report.id)
            candidates, extracted, errors = [], [], []
            for item in sorted(items, key=lambda item: item.report.source):
                if item.error is not None:
                    errors.append({"agent": item.report.source, "error": item.error})
                    continue
                candidates.append(item.report)
                extracted.append(item.feature)
            items.clear()
            pairs = frontend.compare_features(
                [report.source for report in candidates], extracted, reputations, self.weighted_median,
            )
            prepared.append(PreparedGroup(key, reports, candidates, pairs, errors, frontend._mix))

        self.start_selection(prepared)
        selected = []
        for group in prepared:
            count = len(group.candidates)
            if count <= 1:
                selected.append(ConsensusGroup(group, 0 if count else None))
                continue
            affinity = support_matrix(count, group.pairs, group.mix)
            selected.append(self.select_group(group, affinity))
        return selected

    @staticmethod
    def tool3(groups, source):
        """Read this source's agreement with the baseline's shared evidence."""
        return {group.prepared.key: group.reference[source] for group in groups
                if group.reference is not None and source in group.reference}

    @staticmethod
    def source_inputs(groups):
        inputs = {}
        for group in groups:
            if group.source_inputs is not None:
                for source, evidence in group.source_inputs.items():
                    inputs.setdefault(source, {})[group.prepared.key] = evidence
        return inputs


class EquilibriumTools(BaselineTools):
    weighted_median = staticmethod(eqo_median)

    def __init__(self, frontend_for):
        super().__init__(frontend_for)
        self.selector = EquilibriumSelector(None)
        self._inliers = {}

    def reset(self):
        self.selector.reset()
        self._inliers.clear()

    def _default_reliability(self):
        return self.selector.finder.initial_reputation

    def get_reliability(self):
        return {source: {**state, "reliability": state["r"]}
                for source, state in self.selector.finder.get_source_reliability().items()}

    def restore_reputations(self, states):
        self.selector.finder.source_state = {
            source: _SourceHistory(state["r"], state["h"], state["m"], state["n"])
            for source, state in states.items()
        }

    def start_selection(self, prepared):
        self._inliers.clear()

    def select_group(self, group, affinity):
        sources = [report.source for report in group.candidates]
        winner, inliers, scores = self.selector.finder.select(sources, affinity)
        agreement = np.clip(affinity[:, winner], 0.0, 1.0)
        agreement[winner] = 1.0
        self._inliers[group.key] = dict(zip(sources, inliers.tolist()))
        inputs = {source: (affinity[index, winner], index == winner, bool(inliers[index]))
                  for index, source in enumerate(sources)}
        return ConsensusGroup(group, winner, scores, dict(zip(sources, agreement.tolist())), inputs)

    def update_reputations(self, scores_by_source):
        verdicts = {source: [self._inliers[key][source] for key in scores]
                    for source, scores in scores_by_source.items() if scores}
        self.selector.update_from_inliers(verdicts)

    def score_source(self, source, comparisons, previous):
        if previous is not None:
            self.restore_reputations({source: previous})
        scores = {key: 1.0 if winner else float(np.clip(affinity, 0.0, 1.0))
                  for key, (affinity, winner, _) in comparisons.items()}
        if comparisons:
            self.selector.update_from_inliers({source: [inlier for _, _, inlier in comparisons.values()]})
        return scores, self.get_reliability().get(source)


class SenteTruthTools(BaselineTools):
    weighted_median = staticmethod(sente_median)

    def __init__(self, frontend_for):
        super().__init__(frontend_for)
        self.selector = SenteTruthSelector(None)
        self._preview = {}

    def reset(self):
        self.selector.reset()
        self._preview.clear()

    @staticmethod
    def _default_reliability():
        return 0.5

    def get_reliability(self):
        return {source: {"reliability": trust, "credibility": trust}
                for source, trust in self.selector.node_credibility.items()}

    def restore_reputations(self, states):
        self.selector.node_credibility = {source: state["credibility"] for source, state in states.items()}

    def start_selection(self, prepared):
        # Selection for a later object needs the previous object's temporary update.
        # The stored state is only changed after all Tool 3 calls succeed.
        self._preview = self.selector.node_credibility.copy()
        reports = sorted((report for group in prepared for report in group.reports), key=lambda report: report.id)
        for report in reports:
            self._preview.setdefault(report.source, self._default_reliability())

    def select_group(self, group, affinity):
        sources = [report.source for report in group.candidates]
        candidates = [(report.source, str(report.path)) for report in group.candidates]
        report_order = (report.source for report in group.reports)
        plan = select_from_affinity(candidates, affinity, report_order, self._preview)
        self._preview.update(plan.reputations)
        scores = np.array([plan.scores[source] for source in sources])
        indices = {source: i for i, source in enumerate(sources)}
        order = [indices[report.source] for report in group.reports if report.source in indices]
        inputs = {source: affinity[i, [peer for peer in order if peer != i]] for source, i in indices.items()}
        return ConsensusGroup(group, plan.winner, scores, plan.agreement, inputs)

    def update_reputations(self, scores_by_source):
        self.selector.node_credibility.update({source: trust for source, trust in self._preview.items()
                                               if source in scores_by_source})

    def preview_reputation(self, source):
        return self._preview.get(source)

    def score_source(self, source, evidence, previous):
        comparisons, preview = evidence
        scores = {key: float(affinities.mean()) for key, affinities in comparisons.items()}
        if preview is None:
            return scores, previous
        return scores, {"reliability": preview, "credibility": preview}
