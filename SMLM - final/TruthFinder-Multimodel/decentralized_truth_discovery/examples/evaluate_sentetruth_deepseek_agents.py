"""Evaluate SenteTruth with DeepSeek agent tool calls."""

from .evaluate_deepseek_baseline import main as evaluate
from .deepseek_agents import aggregate_batch, collect_reports, drain_features, score_arguments


class SenteTruthProcessWorkflow:
    def __init__(self, client, tools, agents):
        self.client = client
        self.tools = tools
        self.agents = agents
        self.reputations = {}

    def reset(self):
        self.agents.reset()
        self.tools.reset()
        self.reputations = {}

    def get_reliability(self):
        return self.reputations

    def process_batch(self, batch_index, reports, sources):
        assigned = collect_reports(reports, sources)
        self.agents.start(assigned)
        extracted = self.agents.exchange("extract", {s: (batch_index, items) for s, items in assigned.items()})

        self.tools.restore_reputations(self.reputations)
        initial = self.tools._default_reliability()
        weights = {source: self.reputations.get(source, {}).get("reliability", initial) for source in assigned}
        selected = aggregate_batch(self.client, self.tools, batch_index, drain_features(extracted), weights)

        comparisons = self.tools.source_inputs(selected)
        evidence = {source: (comparisons.get(source, {}), self.tools.preview_reputation(source))
                    for source in assigned}
        arguments = score_arguments(batch_index, assigned, selected, evidence)
        scores = self.agents.exchange("score", arguments)
        updated = self.agents.exchange("commit", dict.fromkeys(assigned, ()))
        self.reputations = {source: state for source, state in updated.items() if state is not None}
        return selected, scores


def main(argv=None):
    return evaluate("SenteTruth", SenteTruthProcessWorkflow, argv)


if __name__ == "__main__":
    main()
