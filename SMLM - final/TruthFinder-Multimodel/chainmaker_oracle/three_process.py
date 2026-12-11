"""Wrap the existing source-agent and model processes with the ChainMaker lifecycle."""

from dataclasses import replace
from functools import partial

from decentralized_truth_discovery.examples.agent_processes import SourceRuntime
from decentralized_truth_discovery.examples.deepseek_agents import (
    SourceAgent, aggregate_batch, collect_reports, drain_features, make_ours_tools, score_arguments,
)

from .chain import ChainError
from .journal import PendingBatch
from .replay import InvalidRequest


class OracleSourceAgent(SourceAgent):
    def restore_reputation(self, reputation):
        self.state = reputation.copy() if reputation is not None else None
        self.pending = None


class ThreeProcessListener:
    def __init__(self, chain, replay, publisher, journal, client, tools, runtime_factory):
        self.chain = chain
        self.replay = replay
        self.publisher = publisher
        self.journal = journal
        self.client = client
        self.tools = tools
        self.runtime_factory = runtime_factory
        self.agents = None

    @classmethod
    def from_replay(cls, chain, replay, publisher, journal):
        client_factory = replay.client_factory()
        tools_factory = partial(make_ours_tools, replay.finder_options())
        runtime = partial(
            SourceRuntime, partial(OracleSourceAgent, client_factory, tools_factory),
            workers=replay.options.get("workers", 8),
        )
        return cls(chain, replay, publisher, journal, client_factory(), tools_factory(), runtime)

    def start_runtime(self):
        if self.agents is None:
            self.agents = self.runtime_factory().__enter__()

    def close(self):
        if self.agents is not None:
            agents, self.agents = self.agents, None
            agents.__exit__(None, None, None)

    def exchange(self, sources, operation, arguments):
        self.start_runtime()
        try:
            self.agents.start(sources)
            return self.agents.exchange(operation, arguments)
        except RuntimeError:
            self.close()
            raise

    def finalize_on_chain(self, request, expected, write):
        observed = self.chain.get(request.request_id)
        if observed == request:
            try:
                observed = write()
            except ChainError:
                observed = self.chain.get(request.request_id)
                if observed == request:
                    raise
            if observed != expected:
                observed = self.chain.get(request.request_id)
        if observed != expected:
            raise ChainError(
                f"Request {request.request_id}: on-chain state differs from the prepared {expected.status} outcome."
            )

    def prepare(self, request, sources, reports):
        print(f"Request {request.request_id}: Tool 1 for batch {request.batch_index} ({len(sources)} sources)", flush=True)
        assigned = collect_reports(reports, sources)
        extracted = self.exchange(
            sources, "extract", {source: (request.batch_index, items) for source, items in assigned.items()},
        )
        initial = self.tools.finder._default_reliability()
        weights = {source: self.journal.reputations.get(source, {}).get("reliability", initial) for source in sources}
        selected = aggregate_batch(self.client, self.tools, request.batch_index, drain_features(extracted), weights)
        arguments = score_arguments(request.batch_index, sources, selected, self.tools.source_inputs(selected))
        selections = [
            (group.prepared.key[0], group.selected)
            for group in selected if group.prepared.key[1] == request.modality
        ]
        uri, digest = self.publisher.batch(request, selections)
        self.journal.prepare(PendingBatch(request, uri, digest), arguments)
        return arguments

    def finish(self, pending, arguments):
        request = pending.request
        expected = replace(request, status="completed", result_uri=pending.uri, result_sha256=pending.digest)
        self.finalize_on_chain(
            request, expected, lambda: self.chain.complete(request.request_id, pending.uri, pending.digest),
        )
        print(f"Request {request.request_id}: result is on chain; running Tool 3", flush=True)
        sources = tuple(arguments)
        previous = {source: (self.journal.reputations.get(source),) for source in sources}
        # Restore the same pre-request snapshot on retries, even if a worker
        # committed before the previous listener stopped.
        self.exchange(sources, "restore_reputation", previous)
        self.exchange(sources, "score", arguments)
        updated = self.exchange(sources, "commit", dict.fromkeys(sources, ()))
        self.journal.commit(request.request_id, updated)
        print(f"Request {request.request_id}: reputation committed for {len(sources)} sources", flush=True)

    def step(self):
        if self.journal.pending is not None:
            self.finish(self.journal.pending, self.journal.load_arguments())
            return True

        request = self.chain.next_request()
        if request is None:
            return False
        if request.request_id <= self.journal.last_request:
            raise ChainError(f"Request {request.request_id} is older than or equal to the last reputation commit.")
        try:
            sources, reports, _ = self.replay.inspect_target(request.dataset_id, request.batch_index, request.modality)
        except InvalidRequest as exc:
            expected = replace(request, status="failed", failure=exc.code)
            self.finalize_on_chain(request, expected, lambda: self.chain.fail(request.request_id, exc.code))
            print(f"Request {request.request_id}: {exc}", flush=True)
            return True
        arguments = self.prepare(request, sources, reports)
        self.finish(self.journal.pending, arguments)
        return True
