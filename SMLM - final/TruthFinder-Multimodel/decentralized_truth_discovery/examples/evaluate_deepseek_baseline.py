"""Shared evaluation setup for the two baseline DeepSeek entry points."""

import argparse
from copy import copy
from functools import cache, partial
import os
from pathlib import Path

from decentralized_truth_discovery.baselines.deepseek_tools import EquilibriumTools, SenteTruthTools
from decentralized_truth_discovery.baselines.image_baselines import ImageDigests, atomic_json
from decentralized_truth_discovery.core.chart_images import DEFAULT_CHART_MODEL
from .agent_processes import SourceRuntime
from .compare_multimodal_truth import _image_settings, _make_baseline
from .deepseek_agents import DeepSeekClient, SourceAgent
from .evaluate_deepseek_agents import RATIOS, experiments, run_case


METHODS = {"EqO-RepW": ("eqo", EquilibriumTools), "SenteTruth": ("sentetruth", SenteTruthTools)}


def make_baseline_tools(method, args, *, inference=None):
    digests = ImageDigests()

    @cache
    def frontend_for(modality):
        settings = copy(args)
        settings.modality = modality
        if modality == "image":
            _image_settings(settings)
        return _make_baseline(method, settings, digests, inference=inference).frontend

    return METHODS[method][1](frontend_for)


def main(method, workflow_type, argv=None):
    slug, _ = METHODS[method]
    parser = argparse.ArgumentParser(description=f"Evaluate {method} with the DeepSeek three-tool workflow.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("decentralized_truth_discovery/examples/outputs") / f"deepseek_{slug}")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--reference-input", type=Path)
    parser.add_argument("--ratios", type=int, nargs="+", choices=RATIOS, default=list(RATIOS))
    parser.add_argument("--attack-types", nargs="+", choices=("num", "trend"), default=["num", "trend"])
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--chart-model", default=DEFAULT_CHART_MODEL)
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Recompute cached baseline features.")
    parser.add_argument("--check-only", action="store_true", help="Validate datasets without API calls or inference.")
    args = parser.parse_args(argv)
    if args.workers <= 0 or (args.limit_batches is not None and args.limit_batches <= 0):
        parser.error("--workers and --limit-batches must be positive.")
    args.data_dir = args.data_dir.resolve()
    args.cache_dir = args.cache_dir or args.output_dir / "cache"
    args.ratios = sorted(set(args.ratios))
    args.attack_types = list(dict.fromkeys(args.attack_types))
    digests = ImageDigests()

    if args.check_only:
        count = sum(1 for _ in experiments(args, digests))
        print(f"Validated {count} {method} DeepSeek evaluation cases.", flush=True)
        return
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        parser.error("Set the DEEPSEEK_API_KEY environment variable.")
    if args.device == "auto":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    tools_factory = partial(make_baseline_tools, method, args)
    client_factory = partial(DeepSeekClient, key, model=args.model)
    node_factory = partial(SourceAgent, client_factory, tools_factory, reuse_extractor=not args.refresh)
    summaries = []
    with SourceRuntime(node_factory, workers=args.workers) as agents:
        workflow = workflow_type(client_factory(), tools_factory(), agents)
        for case in experiments(args, digests):
            summaries.append(run_case(workflow, case, args.output_dir))
            atomic_json(args.output_dir / "summary.json", {"method": method, "model": args.model, "cases": summaries})
