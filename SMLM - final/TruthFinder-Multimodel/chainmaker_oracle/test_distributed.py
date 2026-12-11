from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import requests

from .__main__ import Listener
from .chain import Request
from .collection import CollectionError, collect_reports
from .distributed import DistributedReplay, OracleNode
from .publish import Publisher


@dataclass(frozen=True)
class Candidate:
    id: int
    source: str
    object_id: str
    path: Path


def video_routes(_tool, context):
    return {"assignments": [
        {"candidate_id": item["candidate_id"], "modality": "video"} for item in context["candidates"]
    ]}


class DistributedTests(unittest.TestCase):
    def test_fifty_nodes_collect_prefix_before_one_result_is_written(self):
        source_ids = tuple(f"agent-{i}" for i in range(1, 51))
        tokens = {source: f"token-{source}" for source in source_ids}
        request = Request(1, "video", 2, "video", "pending")
        chain = Mock()
        chain.next_request.return_value = request
        chain.get.return_value = request
        chain.complete.side_effect = lambda _, uri, digest: replace(
            request, status="completed", result_uri=uri, result_sha256=digest,
        )
        with TemporaryDirectory() as directory, collect_reports({"port": 0}, tokens) as (collection, port):
            folder = Path(directory)
            batches = {}
            for index in (1, 2, 3):
                reports = [
                    Candidate(i, source, f"clip-{index}", folder / f"{index}-{source}.mp4")
                    for i, source in enumerate(source_ids)
                ]
                for report in reports:
                    report.path.write_bytes(f"{index}:{report.source}".encode())
                batches[index] = reports

            aggregator = Mock()
            aggregator.inspect.return_value = (source_ids, batches, batches[2])
            original_client = Mock()
            aggregator.workflow = SimpleNamespace(client=original_client)

            def aggregate(_request, sources, received_batches):
                self.assertEqual(sources, source_ids)
                self.assertEqual(tuple(received_batches), (1, 2))
                for batch_index, reports in received_batches.items():
                    for report in reports:
                        self.assertEqual(report.path.read_text(), f"{batch_index}:{report.source}")
                        self.assertNotEqual(report.path.parent, folder)
                        routing = aggregator.workflow.client.call(
                            "tool1", {"batch_index": batch_index, "source_id": report.source},
                        )
                        self.assertEqual(routing["assignments"], [{"candidate_id": report.id, "modality": "video"}])
                aggregator.workflow.client.call("tool2", {})
                return [("clip-2", received_batches[2][29])]

            aggregator.aggregate.side_effect = aggregate
            publisher = Publisher(folder / "published", "http://127.0.0.1:8091")
            service = Listener(chain, DistributedReplay(aggregator, collection), publisher)
            node_config = {"url": f"http://127.0.0.1:{port}"}
            node_clients, node_chains, nodes = [], [], []
            for source in source_ids:
                # Each node has a separate chain reader and a separate agent client.
                node_reader = Mock(spec=["next_request"])
                node_reader.next_request.return_value = request
                node_chain_replay = Mock()
                node_chain_replay.inspect.return_value = (source_ids, batches, batches[2])
                client = Mock()
                client.call.side_effect = video_routes
                node_chain_replay.create_client.return_value = client
                nodes.append(OracleNode(source, tokens[source], node_reader, node_chain_replay, node_config))
                node_clients.append(client)
                node_chains.append(node_reader)

            with redirect_stdout(io.StringIO()):
                self.assertFalse(service.step())
                self.assertTrue(nodes[0].step())
                self.assertFalse(nodes[0].step())
                self.assertFalse(service.step())
                chain.complete.assert_not_called()
                with ThreadPoolExecutor(max_workers=8) as pool:
                    self.assertTrue(all(pool.map(OracleNode.step, nodes[1:])))
                self.assertTrue(service.step())

            self.assertEqual(collection.progress(), (100, 100))
            for index, (node_client, node_reader) in enumerate(zip(node_clients, node_chains)):
                self.assertGreaterEqual(node_reader.next_request.call_count, 1)
                self.assertEqual(node_client.call.call_count, 2)
                for call in node_client.call.call_args_list:
                    context = call.args[1]
                    self.assertEqual(context["request_id"], 1)
                    self.assertEqual(context["agent_id"], source_ids[index])
                    self.assertEqual(context["candidates"][0]["candidate_id"], index)
            original_client.call.assert_called_once_with("tool2", {})
            self.assertIs(aggregator.workflow.client, original_client)
            chain.complete.assert_called_once()
            files = list((publisher.directory / "media").glob("*.mp4"))
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].read_bytes(), b"2:agent-30")

    def test_collector_rejects_another_agents_token_and_unknown_archive_paths(self):
        tokens = {"agent-1": "first", "agent-2": "second"}
        request = Request(1, "video", 1, "video", "pending")
        with collect_reports({"port": 0}, tokens) as (collection, port):
            collection.activate(request, tuple(tokens), {1: []})
            result = requests.get(
                f"http://127.0.0.1:{port}/v1/reports/1/agent-2",
                headers={"Authorization": "Bearer first"}, timeout=5,
            )
            self.assertEqual(result.status_code, 401)
            bundle = io.BytesIO()
            with ZipFile(bundle, "w") as archive:
                archive.writestr("report.json", "{}")
                archive.writestr("../outside.mp4", b"invalid")
            with self.assertRaisesRegex(CollectionError, "Unexpected or duplicate archive entries"):
                collection.accept(1, 1, "agent-1", io.BytesIO(bundle.getvalue()), len(bundle.getvalue()))
            self.assertEqual(collection.receipts(1, "agent-1"), [])

    def test_manifest_mismatch_does_not_count_as_received(self):
        request = Request(8, "video", 1, "video", "pending")
        with TemporaryDirectory() as directory, collect_reports({"port": 0}, {"agent-1": "first"}) as (collection, port):
            media = Path(directory) / "clip.mp4"
            media.write_bytes(b"sample")
            expected = Candidate(0, "agent-1", "expected-object", media)
            actual = replace(expected, object_id="different-object")
            collection.activate(request, ("agent-1",), {1: [expected]})
            chain, replay = Mock(), Mock()
            chain.next_request.return_value = request
            replay.inspect.return_value = (("agent-1",), {1: [actual]}, [actual])
            replay.create_client.return_value.call.side_effect = video_routes
            node = OracleNode("agent-1", "first", chain, replay, {"url": f"http://127.0.0.1:{port}"})
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, r"HTTP 400.*inventory"):
                node.step()
            self.assertIsNone(collection.snapshot())


if __name__ == "__main__":
    unittest.main()
