"""Bridge an oracle request to the existing media-agent evaluation workflow."""

import os
from pathlib import Path

from .chain import validate_query


ROOT = Path(__file__).resolve().parent.parent


class InvalidRequest(ValueError):
    """A request that retrying against the current dataset registry cannot resolve."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


class Replay:
    def __init__(self, datasets, options=None):
        self.datasets = {key: (ROOT / path).resolve() for key, path in datasets.items()}
        self.options = options or {}
        self.workflow = None

    def open_dataset(self, dataset_id):
        from decentralized_truth_discovery.examples.evaluate_deepseek_agents import get_sources, manifest_batches

        manifest = self.datasets.get(dataset_id)
        if manifest is None:
            raise InvalidRequest("unknown_dataset", f"Unknown dataset ID: {dataset_id}")
        return get_sources(manifest), manifest_batches(manifest, limit=None)

    def inspect(self, dataset_id, batch_index, modality):
        from decentralized_truth_discovery.examples.evaluate_deepseek_agents import modality_of_file

        validate_query(dataset_id, batch_index, modality)
        sources, batches = self.open_dataset(dataset_id)
        reports = batches.get(batch_index)
        if reports is None:
            raise InvalidRequest("unknown_batch", f"No batch {batch_index} in {dataset_id}.")
        matching = [report for report in reports if modality_of_file(report.path) == modality]
        if not matching:
            raise InvalidRequest("missing_modality", f"No {modality} candidates in batch {batch_index}.")
        if {report.source for report in matching} != set(sources):
            raise InvalidRequest("incomplete_roster", "The requested modality does not have all 50 source identities.")
        return sources, batches, matching

    def create_workflow(self):
        from decentralized_truth_discovery.core import SemanticTruthFinder
        from decentralized_truth_discovery.core.chart_images import DEFAULT_CHART_MODEL
        from decentralized_truth_discovery.examples.deepseek_agents import AgentWorkflow, DeepSeekClient

        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("Set DEEPSEEK_API_KEY in the shell running the listener.")
        options = self.options
        device = options.get("device")
        if device == "auto":
            device = None
        checkpoint = options.get("beats_checkpoint")
        finder = SemanticTruthFinder(
            use_sbert=False, enable_zk_proof=False, local_files_only=options.get("local_files_only", True),
            clip_model=options.get("clip_model") or "openai/clip-vit-base-patch32",
            chart_model=options.get("chart_model") or DEFAULT_CHART_MODEL,
            image_device=device, audio_device=device, beats_checkpoint=Path(checkpoint) if checkpoint else None,
            video_ffmpeg=options.get("ffmpeg"),
        )
        client = DeepSeekClient(key, model=options.get("model") or os.getenv("DEEPSEEK_MODEL") or "deepseek-flash")
        return AgentWorkflow(client, finder, workers=options.get("workers", 8))

    def run(self, request):
        sources, batches, _ = self.inspect(request.dataset_id, request.batch_index, request.modality)
        if self.workflow is None:
            self.workflow = self.create_workflow()
        self.workflow.finder.reset()
        for index, reports in batches.items():
            print(f"Request {request.request_id}, replaying batch {index} through {request.batch_index}", flush=True)
            selected, _ = self.workflow.process_batch(index, reports, sources)
            if index == request.batch_index:
                return [
                    (group.prepared.key[0], group.selected)
                    for group in selected
                    if group.prepared.key[1] == request.modality
                ]
        raise RuntimeError("The validated target batch disappeared from the replay.")
