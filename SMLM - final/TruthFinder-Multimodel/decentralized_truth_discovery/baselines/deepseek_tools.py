"""Stage the baseline algorithms for the DeepSeek agent workflow."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ..examples.deepseek_media_tools import Candidate, ConsensusGroup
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

    def tool1(self, groups, reputations):
        """Calculate pairwise components with the baseline's batch-start weights."""
        prepared = []
        # Candidate IDs preserve manifest order across the independent agent calls.
        for key, reports in sorted(groups.items(), key=lambda entry: min(report.id for report in entry[1])):
            reports = sorted(reports, key=lambda report: report.id)
            frontend = self.frontend_for(key[1])
            by_source = {report.source: report for report in reports}
            frame = pd.DataFrame({"website": list(by_source), "object": key[0],
                                  "fact": [str(report.path) for report in reports]})
            _, valid, pairs, errors = next(frontend.build_pairwise(frame, reputations, self.weighted_median))
            candidates = [by_source[source] for source, _ in valid]
            prepared.append(PreparedGroup(key, reports, candidates, pairs, errors, frontend._mix))
        return prepared

    def tool2(self, prepared):
        """Build support matrices and select, keeping method-specific consensus evidence."""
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

    def start_selection(self, prepared):
        self._inliers.clear()

    def select_group(self, group, affinity):
        sources = [report.source for report in group.candidates]
        winner, inliers, scores = self.selector.finder.select(sources, affinity)
        agreement = np.clip(affinity[:, winner], 0.0, 1.0)
        agreement[winner] = 1.0
        self._inliers[group.key] = dict(zip(sources, inliers.tolist()))
        return ConsensusGroup(group, winner, scores, dict(zip(sources, agreement.tolist())))

    def update_reputations(self, scores_by_source):
        verdicts = {source: [self._inliers[key][source] for key in scores]
                    for source, scores in scores_by_source.items() if scores}
        self.selector.update_from_inliers(verdicts)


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
        return ConsensusGroup(group, plan.winner, scores, plan.agreement)

    def update_reputations(self, scores_by_source):
        self.selector.node_credibility.update({source: trust for source, trust in self._preview.items()
                                               if source in scores_by_source})
