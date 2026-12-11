from contextlib import closing
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from unittest.mock import MagicMock, Mock

import pytest

from decentralized_truth_discovery.examples.agent_processes import SourceRuntime
from decentralized_truth_discovery.examples.deepseek_agents import AgentWorkflow, candidate_reports
from test_deepseek_baseline_agents import make_batch
from test_deepseek_processes import FixtureClient, fixture_tools

from .chain import ChainError, Request
from .journal import PendingBatch, ReputationJournal, locked_directory
from .publish import Publisher
from .replay import Replay
from .three_process import OracleSourceAgent, ThreeProcessListener


class FixtureChain:
    def __init__(self, requests, calls):
        self.records = {request.request_id: request for request in requests}
        self.calls = calls
        self.writes = []
        self.polls = 0

    def next_request(self):
        self.polls += 1
        return next((request for request in self.records.values() if request.status == "pending"), None)

    def get(self, request_id):
        return self.records.get(request_id)

    def complete(self, request_id, uri, digest):
        request = self.get(request_id)
        assert request.status == "pending"
        result = replace(request, status="completed", result_uri=uri, result_sha256=digest)
        self.records[request_id] = result
        self.writes.append(request_id)
        (self.calls / f"{request.batch_index}-on-chain").touch()
        return result


class OracleFixtureClient(FixtureClient):
    def call(self, name, context):
        if name == "tool3":
            assert (self.journal / f"{context['batch_index']}-on-chain").is_file()
        return super().call(name, context)


def test_target_batches_match_reference_and_keep_reputation_across_datasets_and_restarts(tmp_path):
    calls = tmp_path / "chain-calls"
    calls.mkdir()
    reference_calls = tmp_path / "reference-calls"
    reference_calls.mkdir()
    sources = tuple(sorted(f"agent-{i}" for i in range(1, 51)))
    requests = (Request(12, "first", 5, "video", "pending"), Request(13, "second", 3, "audio", "pending"))
    batches, datasets = {}, {}
    for request in requests:
        batch = make_batch(tmp_path, request.batch_index, request.modality)
        path = batch["items"][0]["response"]
        batch["items"].extend(
            {"agent": f"agent-{i}", "object": f"singleton-{i}", "response": path}
            for i in range(5, 51)
        )
        batches[request.dataset_id] = batch
        manifest = tmp_path / f"{request.dataset_id}.json"
        earlier = {"batchIndex": 1, "items": [{"agent": "agent-1", "response": "unusable-earlier-file"}]}
        manifest.write_text(json.dumps({"job": {"batches": [earlier, batch]}}), encoding="utf-8")
        datasets[request.dataset_id] = manifest

    tools_factory = partial(fixture_tools, "ours", tmp_path / "model.log")
    client_factory = partial(OracleFixtureClient, calls, len(sources))
    runtime_factory = partial(SourceRuntime, partial(OracleSourceAgent, client_factory, tools_factory), workers=4)
    reference_tools = tools_factory()
    reference = AgentWorkflow(FixtureClient(reference_calls), reference_tools.finder, workers=4)
    reference.tools = reference_tools
    replay = Replay(datasets)
    chain = FixtureChain(requests, calls)
    publisher = Publisher(tmp_path / "published", "http://127.0.0.1:8091")

    directory = tmp_path / "state"
    for request in requests:
        with locked_directory(directory):
            journal = ReputationJournal(directory, "fixture-chain")
            with closing(ThreeProcessListener(chain, replay, publisher, journal,
                                              client_factory(), tools_factory(), runtime_factory)) as listener:
                groups, _ = reference.process_batch(
                    request.batch_index, candidate_reports(batches[request.dataset_id], tmp_path), sources,
                )
                assert listener.step()
                assert journal.last_request == request.request_id
                assert journal.reputations == reference.get_reliability()
                source_pid, model_pid = listener.agents.source_process.pid, listener.agents.model_process.pid
                assert len({os.getpid(), source_pid, model_pid}) == 3
                for phase in ("tool1", "tool3"):
                    paths = tuple(calls.glob(f"{request.batch_index}-{phase}-*.jsonl"))
                    assert len(paths) == 50
                    for path in paths:
                        _, pid, _, _ = json.loads(path.read_text(encoding="utf-8"))
                        assert pid == source_pid
                _, aggregator_pid, _, _ = json.loads(
                    (calls / f"{request.batch_index}-tool2-None.jsonl").read_text(encoding="utf-8")
                )
                assert aggregator_pid == os.getpid()
                result = chain.get(request.request_id)
                manifest = json.loads(
                    (publisher.directory / "results" / f"{result.result_sha256}.json").read_bytes()
                )
                selected = [group.selected for group in groups]
                assert [item["source_id"] for item in manifest["results"]] == [item.source for item in selected]
                for item, candidate in zip(manifest["results"], selected):
                    assert item["sha256"] == hashlib.sha256(candidate.path.read_bytes()).hexdigest()

    assert chain.writes == [12, 13]
    assert not list(calls.glob("1-*.jsonl"))
    assert not (directory / "pending-tool3.pkl").exists()
    assert any(line.startswith("infer ") for line in (tmp_path / "model.log").read_text().splitlines())


def test_resume_tool3_after_lost_reply_and_interrupted_reputation_commit(tmp_path):
    request = Request(40, "video", 5, "video", "pending")
    expected = PendingBatch(request, "http://files/result.json", "a" * 64)
    chain = FixtureChain((request,), tmp_path)
    submit = chain.complete

    def lost_reply(*args):
        submit(*args)
        raise ChainError("The transaction was accepted but the reply was lost.")

    chain.complete = lost_reply
    initial = {"alpha": 2.0, "beta": 1.0, "reliability": 2.0 / 3.0}
    updated = {"alpha": 3.0, "beta": 1.0, "reliability": 0.75}
    arguments = {"agent-1": (5, [], {})}
    runtime = MagicMock()
    runtime.__enter__.return_value = runtime

    def exchange(operation, args):
        if operation == "restore_reputation":
            assert args == {"agent-1": (initial,)}
        if operation == "score":
            assert chain.get(40).status == "completed"
            assert args == arguments
        if operation == "commit":
            return {"agent-1": updated}
        return {}

    runtime.exchange.side_effect = exchange
    replay = Mock()
    directory = tmp_path / "state"
    with locked_directory(directory):
        journal = ReputationJournal(directory, "fixture-chain")
        journal.save({"agent-1": initial}, 39, None)
        journal.prepare(expected, arguments)
        journal.commit = Mock(side_effect=OSError("interrupted before checkpoint commit"))
        with closing(ThreeProcessListener(chain, replay, Mock(), journal, Mock(), Mock(), lambda: runtime)) as service:
            with pytest.raises(OSError, match="interrupted"):
                service.step()
        assert journal.pending == expected

    with locked_directory(directory):
        journal = ReputationJournal(directory, "fixture-chain")
        with closing(ThreeProcessListener(chain, replay, Mock(), journal, Mock(), Mock(), lambda: runtime)) as service:
            assert service.step()
            assert not service.step()
        assert journal.reputations == {"agent-1": updated}
        assert journal.last_request == 40
        assert journal.pending is None
    assert chain.writes == [40]
    assert chain.polls == 1
    replay.inspect_target.assert_not_called()
    assert [call.args[0] for call in runtime.exchange.call_args_list] == ["restore_reputation", "score", "commit"] * 2


def test_state_directory_has_one_listener_and_is_bound_to_chain(tmp_path):
    with locked_directory(tmp_path):
        journal = ReputationJournal(tmp_path, "first")
        journal.save({}, 1, None)
        with pytest.raises(RuntimeError, match="Cannot lock"), locked_directory(tmp_path):
            pytest.fail("A second listener acquired the same state directory")
    with locked_directory(tmp_path):
        with pytest.raises(ValueError, match="different chain"):
            ReputationJournal(tmp_path, "another")
