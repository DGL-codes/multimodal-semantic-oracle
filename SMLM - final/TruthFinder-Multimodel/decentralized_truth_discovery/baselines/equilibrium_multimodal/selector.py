"""用 EqO-RepW 自己的批前信誉构建媒体相似度并选优。"""

from collections import defaultdict

import numpy as np

from ...core.equilibrium_truth_finder import EquilibriumTruthFinder


def weighted_median(values, weights):
    """沿用现有媒体前端的加权中位数与等权兜底。"""
    if not weights.any():
        weights = np.ones_like(weights)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, weights.sum() / 2, side="left")]])


class EquilibriumSelector:
    """每批先固定信誉，再为各对象选优，最后更新一次来源状态。"""

    def __init__(self, frontend):
        self.frontend = frontend
        self.finder = EquilibriumTruthFinder()

    def reset(self):
        self.finder.reset_history()

    def update_from_inliers(self, verdicts):
        # 多对象扩展仍只更新一次。来源的多数判定生效，平票保留内点资格。
        self.finder.update({source: 2 * sum(flags) >= len(flags) for source, flags in verdicts.items()})

    def process_batch(self, frame):
        batch_trust = self.finder.reputations_for(frame["website"].unique())
        verdicts = defaultdict(list)
        selections, sources_by_object = {}, {}
        for obj, candidates, affinity, errors in self.frontend.build_affinities(frame, batch_trust, weighted_median):
            sources = [source for source, _ in candidates]
            sources_by_object[obj] = sources
            selected = candidates[0][1] if len(candidates) == 1 else None
            scores_by_source, inliers_by_source = {}, {}
            if len(candidates) > 1:
                winner, inliers, scores = self.finder.select(sources, affinity)
                selected = candidates[winner][1]
                scores_by_source = dict(zip(sources, scores.tolist()))
                inliers_by_source = dict(zip(sources, inliers.tolist()))
                for source, inlier in inliers_by_source.items():
                    verdicts[source].append(inlier)
            selections[obj] = {
                "selected": selected, "errors": errors,
                "selection_scores": scores_by_source, "inliers": inliers_by_source,
            }

        self.update_from_inliers(verdicts)
        for obj, sources in sources_by_object.items():
            selections[obj]["source_reliability"] = self.finder.reputations_for(sources)
        return selections
