"""Oracle node and aggregator adapters around the original media workflow."""

import json
import mimetypes
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import quote, urlsplit
from zipfile import ZIP_STORED, ZipFile

import requests

from .chain import ChainError
from .collection import DEFAULT_PORT, candidate_inventory, media_name, report_identity


class ReportRoutingClient:
    def __init__(self, client, received_routes):
        self.client = client
        self.received_routes = received_routes

    def call(self, name, context):
        if name == "tool1":
            return self.received_routes[context["batch_index"], context["source_id"]]
        return self.client.call(name, context)


class DistributedReplay:
    def __init__(self, replay, collection):
        self.replay = replay
        self.collection = collection
        self.progress = None

    def run(self, request):
        plan = self.collection.plan
        if plan is None or plan.request != request:
            sources, batches, _ = self.replay.inspect(request.dataset_id, request.batch_index, request.modality)
            prefix = {index: reports for index, reports in batches.items() if index <= request.batch_index}
            self.collection.activate(request, sources, prefix)
            self.progress = None
        snapshot = self.collection.snapshot()
        progress = self.collection.progress()
        if progress != self.progress:
            print(f"Request {request.request_id}: received {progress[0]}/{progress[1]} node bundles", flush=True)
            self.progress = progress
        if snapshot is None:
            return None

        sources, batches, routes = snapshot
        if self.replay.workflow is None:
            self.replay.workflow = self.replay.create_workflow()
        workflow = self.replay.workflow
        client = workflow.client
        workflow.client = ReportRoutingClient(client, routes)
        try:
            return self.replay.aggregate(request, sources, batches)
        finally:
            workflow.client = client


class OracleNode:
    def __init__(self, agent_id, token, chain, replay, config):
        if not agent_id or not token:
            raise ValueError("Set the agent ID and ORACLE_NODE_TOKEN for this node.")
        address = config.get("url", f"http://127.0.0.1:{DEFAULT_PORT}").rstrip("/")
        endpoint = urlsplit(address)
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc or (
            endpoint.username is not None or endpoint.query or endpoint.fragment
        ):
            raise ValueError("collection.url must be an HTTP(S) URL without credentials or a query.")
        self.address = address
        self.agent_id = agent_id
        self.headers = {"Authorization": f"Bearer {token}"}
        self.timeout = config.get("timeout_seconds", 120)
        self.chain = chain
        self.replay = replay
        self.client = None
        self.request = None
        self.own_batches = {}

    def route(self, request, batch_index, reports):
        from decentralized_truth_discovery.examples.deepseek_agents import route_candidates

        if self.client is None:
            self.client = self.replay.create_client()
        context = {
            **report_identity(request, batch_index, self.agent_id),
            "source_id": self.agent_id,
            "candidates": [
                {"candidate_id": item.id, "extension": item.path.suffix.lower(),
                 "mime_type": mimetypes.guess_type(item.path.name)[0]}
                for item in reports
            ],
        }
        for attempt in range(3):
            routing = self.client.call("tool1", context)
            try:
                route_candidates(reports, routing)
                return routing
            except ValueError as exc:
                if attempt == 2:
                    raise
                context["validation_feedback"] = str(exc)

    def upload(self, url, request, batch_index, reports):
        routing = self.route(request, batch_index, reports)
        with TemporaryDirectory(prefix="oracle-node-") as directory:
            bundle = Path(directory) / "bundle.zip"
            missing = []
            with ZipFile(bundle, "w", compression=ZIP_STORED) as archive:
                for report in reports:
                    if report.path.is_file():
                        archive.write(report.path, media_name(report))
                    else:
                        missing.append(report.id)
                payload = report_identity(request, batch_index, self.agent_id)
                payload.update(candidates=candidate_inventory(reports), routing=routing, missing=missing)
                archive.writestr("report.json", json.dumps(payload, ensure_ascii=False))
            with bundle.open("rb") as stream:
                response = requests.put(
                    url, data=stream, headers=self.headers,
                    timeout=self.timeout, allow_redirects=False,
                )
                self.check_response(response)

    @staticmethod
    def check_response(response):
        if response.status_code != 200:
            raise RuntimeError(f"Collector HTTP {response.status_code}: {response.text[:240]}")

    def step(self):
        request = self.chain.next_request()
        if request is None:
            self.request = None
            self.own_batches = {}
            return False
        url = f"{self.address}/v1/reports/{request.request_id}/{quote(self.agent_id, safe='')}"
        response = requests.get(url, headers=self.headers, timeout=self.timeout, allow_redirects=False)
        if response.status_code == 409:
            return False
        self.check_response(response)
        received = set(response.json()["received_batches"])
        if self.request != request:
            sources, batches, _ = self.replay.inspect(request.dataset_id, request.batch_index, request.modality)
            if self.agent_id not in sources:
                raise ValueError(f"{self.agent_id} is outside the roster of {request.dataset_id}.")
            self.own_batches = {
                index: [report for report in reports if report.source == self.agent_id]
                for index, reports in batches.items() if index <= request.batch_index
            }
            self.request = request
            print(f"{self.agent_id}: interpreted request {request.request_id} "
                  f"({request.dataset_id}, batch {request.batch_index}, {request.modality})", flush=True)
        uploaded = 0
        for index, reports in self.own_batches.items():
            if index not in received:
                self.upload(f"{url}/{index}", request, index, reports)
                uploaded += 1
        if uploaded:
            print(f"{self.agent_id}: uploaded {uploaded} bundle(s) for request {request.request_id}", flush=True)
        return bool(uploaded)

    def run(self, poll_seconds):
        while True:
            try:
                self.step()
            except (ChainError, OSError, RuntimeError, ValueError) as exc:
                print(f"{self.agent_id} will retry: {exc}", file=sys.stderr, flush=True)
            time.sleep(poll_seconds)
