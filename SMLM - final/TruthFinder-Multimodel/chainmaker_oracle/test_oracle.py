import base64
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import Mock, patch

from .__main__ import Listener
from .chain import ChainError, Cmc, Request, parse_record, read_response
from .publish import Publisher
from .replay import InvalidRequest, Replay


def abi_string(value):
    data = value.encode("ascii")
    return (32).to_bytes(32, "big") + len(data).to_bytes(32, "big") + data + b"\0" * (-len(data) % 32)


class ChainTests(unittest.TestCase):
    def test_parse_base64_hex_and_text_cmc_results(self):
        record = "pending|3|weather|12|image|||"
        abi = abi_string(record)
        for value in (record, f"[{record}]", base64.b64encode(abi).decode(), "0x" + abi.hex(), list(abi)):
            with self.subTest(value=value):
                response = {"code": 0, "contract_result": {"result": value}}
                request = parse_record(read_response(f"[SDK] ready\n{json.dumps(response, indent=2)}"))
                self.assertEqual(request, Request(3, "weather", 12, "image", "pending"))
        self.assertIsNone(parse_record("missing"))

    def test_empty_queue_response_from_chainmaker_cmc(self):
        stdout = '{"contract_result":{"gas_used":3251,"result":"[missing]"},"message":"SUCCESS","tx_id":"test"}'
        self.assertIsNone(parse_record(read_response(stdout)))

    def test_contract_error_does_not_look_like_success(self):
        with self.assertRaisesRegex(ChainError, "reporter only"):
            read_response('{"code":0,"contract_result":{"code":1,"message":"reporter only"}}')
        with self.assertRaisesRegex(ChainError, "ChainMaker rejected"):
            read_response('{"code":2,"message":"rejected"}')
        with self.assertRaisesRegex(ChainError, "Malformed"):
            parse_record("completed|1|weather|1|image|||")

    def test_failed_cmc_transaction_preserves_revert_message_and_id(self):
        response = {"code": 4, "tx_id": "tx-9", "contract_result": {"message": "execution reverted"}}
        with self.assertRaisesRegex(ChainError, r"execution reverted \(tx_id=tx-9\)"):
            read_response(json.dumps(response))

    @patch("chainmaker_oracle.chain.subprocess.run")
    def test_cli_uses_the_same_parameters_as_the_contract(self, run):
        chain = Cmc({"command": ["cmc"], "sdk_config": "test.yml", "abi_file": "test.abi",
                     "contract_name": "multimodal_oracle"})
        run.return_value = SimpleNamespace(
            returncode=0, stdout=json.dumps({"contract_result": {"result": "[submitted|3]"}})
        )
        self.assertEqual(chain.submit("weather", 12, "image"), 3)
        command = run.call_args.args[0]
        self.assertEqual(command[:5], ["cmc", "client", "contract", "user", "invoke"])
        self.assertIn("--method=requestOracle", command)
        self.assertIn("--sync-result=true", command)
        params = next(arg.partition("=")[2] for arg in command if arg.startswith("--params="))
        self.assertEqual(json.loads(params), [{"string": "weather"}, {"string": "12"}, {"string": "image"}])


class ReplayTests(unittest.TestCase):
    def test_preserves_batch_order_and_only_filters_the_returned_results(self):
        replay = Replay({})
        reports = ["mixed image and audio reports from all sources"]
        replay.inspect = Mock(return_value=(("agent-1", "agent-2"), {1: ["previous"], 3: reports}, reports))
        audio = SimpleNamespace(prepared=SimpleNamespace(key=("audio-1", "audio")), selected="track")
        image = SimpleNamespace(prepared=SimpleNamespace(key=("image-1", "image")), selected="pic")
        unavailable = SimpleNamespace(prepared=SimpleNamespace(key=("audio-2", "audio")), selected=None)
        workflow = replay.workflow = Mock()
        workflow.process_batch.side_effect = [([], {}), ([audio, image, unavailable], {})]
        with redirect_stdout(io.StringIO()):
            selected = replay.run(Request(1, "mixed", 3, "audio", "pending"))
        workflow.finder.reset.assert_called_once()
        self.assertEqual([call.args for call in workflow.process_batch.call_args_list], [
            (1, ["previous"], ("agent-1", "agent-2")),
            (3, reports, ("agent-1", "agent-2")),
        ])
        self.assertEqual(selected, [("audio-1", "track"), ("audio-2", None)])


class ListenerTests(unittest.TestCase):
    def test_result_write_is_retried_without_replaying_and_contains_all_objects(self):
        request = Request(7, "video", 1, "video", "pending")
        with TemporaryDirectory() as folder:
            media = Path(folder) / "candidate.mp4"
            media.write_bytes(b"test media")
            publisher = Publisher(Path(folder) / "public", "http://127.0.0.1:8091")
            replay = Mock()
            replay.run.return_value = [("对象", SimpleNamespace(path=media, source="agent-5")), ("empty", None)]
            chain = Mock()
            chain.next_request.return_value = request
            chain.get.return_value = request
            chain.complete.side_effect = ChainError("timeout")
            listener = Listener(chain, replay, publisher)
            with self.assertRaisesRegex(ChainError, "timeout"):
                listener.step()
            _, uri, digest = chain.complete.call_args.args
            data = (publisher.directory / "results" / f"{digest}.json").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
            batch = json.loads(data)
            self.assertEqual(batch["request_id"], request.request_id)
            self.assertEqual([row["object_id"] for row in batch["results"]], ["对象", "empty"])
            first, empty = batch["results"]
            self.assertEqual(empty["status"], "no_valid_candidate")
            self.assertEqual(first["source_id"], "agent-5")
            self.assertEqual(
                (publisher.directory / "media" / f"{first['sha256']}.mp4").read_bytes(), media.read_bytes()
            )
            chain.complete.side_effect = None
            chain.complete.return_value = replace(request, status="completed", result_uri=uri, result_sha256=digest)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(listener.step())
            self.assertEqual(chain.complete.call_count, 2)
            replay.run.assert_called_once_with(request)

    def test_invalid_query_can_finish_without_publishing(self):
        request = Request(1, "unknown", 1, "audio", "pending")
        replay, publisher, chain = Mock(), Mock(), Mock()
        replay.run.side_effect = InvalidRequest("unknown_dataset", "Missing")
        chain.next_request.return_value = request
        chain.get.return_value = request
        chain.fail.return_value = replace(request, status="failed", failure="unknown_dataset")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertTrue(Listener(chain, replay, publisher).step())
        chain.fail.assert_called_once_with(1, "unknown_dataset")
        publisher.batch.assert_not_called()

    def test_does_not_write_when_request_finished_during_replay(self):
        request = Request(3, "video", 1, "video", "pending")
        confirmed = replace(request, status="completed", result_uri="http://files/confirmed.json",
                            result_sha256="a" * 64)
        replay, publisher, chain = Mock(), Mock(), Mock()
        publisher.batch.return_value = ("http://files/local.json", "b" * 64)
        chain.next_request.return_value = request
        chain.get.return_value = confirmed
        with redirect_stdout(io.StringIO()) as output:
            self.assertTrue(Listener(chain, replay, publisher).step())
        self.assertEqual(json.loads(output.getvalue())["result_sha256"], confirmed.result_sha256)
        chain.complete.assert_not_called()

    def test_reads_confirmed_result_after_write_error(self):
        request = Request(3, "video", 1, "video", "pending")
        uri, digest = "http://files/confirmed.json", "a" * 64
        confirmed = replace(request, status="completed", result_uri=uri, result_sha256=digest)
        replay, publisher, chain = Mock(), Mock(), Mock()
        publisher.batch.return_value = (uri, digest)
        chain.next_request.return_value = request
        chain.get.side_effect = [request, confirmed]
        chain.complete.side_effect = ChainError("execution reverted")
        listener = Listener(chain, replay, publisher)
        with redirect_stdout(io.StringIO()) as output:
            self.assertTrue(listener.step())
        self.assertEqual(json.loads(output.getvalue())["status"], "completed")
        self.assertIsNone(listener.prepared)
        chain.complete.assert_called_once_with(3, uri, digest)


if __name__ == "__main__":
    unittest.main()
