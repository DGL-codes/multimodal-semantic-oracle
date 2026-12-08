"""Apply the repository's SenteTruth selection and update to media affinities."""

from dataclasses import dataclass

import numpy as np


def weighted_median(values, weights):
    # An all-zero group uses equal weights locally, leaving stored credibility unchanged.
    if not weights.any():
        weights = np.ones_like(weights)
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, weights.sum() / 2, side="left")]])


@dataclass(frozen=True)
class SenteTruthSelection:
    winner: int
    agreement: dict[str, float]
    scores: dict[str, float]
    reputations: dict[str, float]


def select_from_affinity(candidates, affinity, report_order, trust):
    """Compute selection and the next per-source values without changing trust."""
    index_by_source = {source: index for index, (source, _) in enumerate(candidates)}
    sources = [source for source in report_order if source in index_by_source]
    order = [index_by_source[source] for source in sources]
    affinity = affinity[np.ix_(order, order)]
    count = len(order)
    agreement = affinity[~np.eye(count, dtype=bool)].reshape(count, count - 1).mean(axis=1).tolist()
    credibility = [trust[source] for source in sources]
    scores = [previous * current for previous, current in zip(credibility, agreement)]
    winner = order[np.argmax(scores)]

    # SenteTruth Eq. (4) preserves the credibility mass of participating sources.
    total_score = sum(scores)
    updated = {}
    if abs(total_score) > 1e-12:
        normalization = sum(credibility) / total_score
        updated = {source: normalization * previous * current
                   for source, previous, current in zip(sources, credibility, agreement)}
    return SenteTruthSelection(winner, dict(zip(sources, agreement)), dict(zip(sources, scores)), updated)


class SenteTruthSelector:
    def __init__(self, frontend):
        self.frontend = frontend
        self.node_credibility = {}

    def reset(self):
        self.node_credibility.clear()

    def process_batch(self, frame):
        trust = self.node_credibility
        for source in frame["website"]:
            trust.setdefault(source, 0.5)
        batch_trust = trust.copy()
        groups = {
            obj: (candidates, affinity, errors)
            for obj, candidates, affinity, errors in self.frontend.build_affinities(frame, batch_trust, weighted_median)
        }

        selections = {}
        # SenteTruth updates after each object in the original report order.
        for obj, reports in frame.groupby("object", sort=False):
            candidates, affinity, errors = groups[obj]
            selected = candidates[0][1] if len(candidates) == 1 else None
            if len(candidates) > 1:
                plan = select_from_affinity(candidates, affinity, reports["website"], trust)
                selected = candidates[plan.winner][1]
                trust.update(plan.reputations)
            selections[obj] = {"selected": selected, "errors": errors}
        return selections
