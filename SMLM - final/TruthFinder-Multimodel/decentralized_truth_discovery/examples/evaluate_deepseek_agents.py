"""Evaluate media truth discovery with DeepSeek agents and the existing DataAcc scorers."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
import os
from pathlib import Path
from typing import Callable

from decentralized_truth_discovery.baselines.ground_truth_evaluator import GroundTruthImageScorer, weather_facts
from decentralized_truth_discovery.baselines.image_baselines import ImageDigests, atomic_json
from decentralized_truth_discovery.core.chart_images import DEFAULT_CHART_MODEL
from .compare_multimodal_truth import _evaluate, _prepare_cases
from .dataset_reference import reference_input
from .agent_processes import SourceRuntime
from .deepseek_agents import (
    DeepSeekClient, MEDIA_EXTENSIONS, OursProcessWorkflow, SourceAgent, candidate_reports, make_ours_tools,
)


MANIFESTS = {"image": "pic_demo", "audio": "audio_demo", "video": "video_demo", "mixed": "multimodal_demo"}
RATIOS = tuple(range(0, 51, 10))


@dataclass
class Experiment:
    dataset: str
    attack: str
    ratio: int
    path: Path
    sources: tuple[str, ...]
    batches: dict
    score: Callable


def read_manifest(path, limit=None):
    payload = json.loads(path.read_text(encoding="utf-8"))
    batches = sorted(payload["job"]["batches"], key=lambda batch: int(batch["batchIndex"]))
    indices = [int(batch["batchIndex"]) for batch in batches]
    if not batches or len(set(indices)) != len(indices):
        raise ValueError(f"Expected nonempty batches with unique indices: {path}")
    return payload, batches[:limit]


def manifest_batches(path, limit):
    _, batches = read_manifest(path, limit)
    return {int(batch["batchIndex"]): candidate_reports(batch, path.parent) for batch in batches}


def get_sources(clean):
    _, batches = read_manifest(clean)
    sources = tuple(sorted({str(item["agent"]) for batch in batches for item in batch["items"]}))
    if len(sources) != 50:
        raise ValueError(f"Expected a roster of 50 sources across {clean}, found {len(sources)}.")
    return sources


def modality_of_file(path):
    suffix = path.suffix.lower()
    for modality, extensions in MEDIA_EXTENSIONS.items():
        if suffix in extensions:
            return modality
    raise ValueError(f"Unsupported media file: {path}")


def validate_batches(batches, sources, *, check_files):
    for batch_index, reports in batches.items():
        seen = set()
        for report in reports:
            modality = modality_of_file(report.path)
            key = (report.object_id, modality, report.source)
            if report.source not in sources or key in seen:
                raise ValueError(f"Unexpected or repeated report in batch {batch_index}: {key!r}.")
            seen.add(key)
            if check_files and not report.path.is_file():
                raise FileNotFoundError(report.path)


def conventional_experiments(args, clean, sources, digests):
    # The existing evaluation helpers select and validate the experiment files.
    cases, references = _prepare_cases(args, digests)
    for case in cases:
        if case.ratio == 0 and case.attack != args.attack_types[0] and case.attack != "clean":
            continue
        score = _evaluate(args, case, references, digests)

        def score_selection(batch_index, object_id, modality, selected, scorer=score, kind=args.modality):
            if modality != kind:
                raise ValueError(f"Expected a {kind} evaluation group, got {modality} for {object_id!r}.")
            return scorer((batch_index, object_id), selected)

        yield Experiment(clean.stem, "clean" if case.ratio == 0 else case.attack, case.ratio,
                         case.path, sources, manifest_batches(case.path, args.limit_batches), score_selection)


def image_facts(path, payload, batches, digests):
    from .compare_image_robustness import ground_truth_records, read_chart_record

    images = {(index, report.object_id, report.source): report.path for index, reports in batches.items()
              for report in reports if modality_of_file(report.path) == "image"}
    if not images:
        return {}
    saved = ground_truth_records(payload, images)
    records = {}
    for key, image in images.items():
        if saved is None:
            original = read_chart_record(path.parent, {"agent": key[2],
                                          "response": image.relative_to(path.parent).as_posix()}, digests)
            records[key] = {"facts": original["facts"], "image_sha256": original["digest"],
                            "source": "clean_generation_spec", "record_path": original["spec_path"]}
            continue
        record = saved[key]
        if (path.parent / record["image"]).resolve() != image or digests(image) != record["image_sha256"]:
            raise ValueError(f"Image ground truth does not match candidate {image}.")
        records[key] = {"facts": weather_facts(record["facts"]), "image_sha256": record["image_sha256"],
                        "source": "saved_image_ground_truth", "record_path": str(path)}
    return records


def mixed_experiments(args, clean, sources, digests):
    from decentralized_truth_discovery.baselines.audio_reference_evaluator import score_audio_selection
    from decentralized_truth_discovery.baselines.video_reference_evaluator import score_video_selection

    reference = reference_input(clean, args.reference_input)
    reference_path = reference or clean
    ref_payload, ref_raw = read_manifest(reference_path, args.limit_batches)
    ref_batches = {int(batch["batchIndex"]): candidate_reports(batch, reference_path.parent) for batch in ref_raw}
    ref_facts = image_facts(reference_path, ref_payload, ref_batches, digests)
    references = {}
    for index, reports in ref_batches.items():
        for report in reports:
            if report.source != "agent-1":
                continue
            modality = modality_of_file(report.path)
            if modality == "video" and reference_path == clean:
                raise ValueError(f"Video evaluation requires an independent {clean.name} reference or --reference-input.")
            if not report.path.is_file():
                raise FileNotFoundError(report.path)
            key = index, report.object_id, modality
            if key in references:
                raise ValueError(f"Duplicate mixed evaluation reference: {key!r}.")
            if modality == "image":
                references[key] = {"batch_index": index, "object": report.object_id,
                                   **ref_facts[index, report.object_id, report.source]["facts"]}
            else:
                references[key] = report.path

    for ratio in args.ratios:
        for attack in (args.attack_types if ratio else ("clean",)):
            path = clean if ratio == 0 else clean.with_name(f"{clean.stem}_{ratio}bad_{attack}.json")
            payload, raw = read_manifest(path, args.limit_batches)
            batches = {int(batch["batchIndex"]): candidate_reports(batch, path.parent) for batch in raw}
            facts = image_facts(path, payload, batches, digests)
            labels = {}
            keys = set()
            for index, reports in batches.items():
                for report in reports:
                    modality = modality_of_file(report.path)
                    key = index, report.object_id, modality
                    keys.add(key)
                    if modality == "video" and report.path == references.get(key):
                        raise ValueError(f"Candidate and reference reuse the same video for {key!r}.")
                    if modality == "image":
                        labels[index, report.object_id, str(report.path)] = facts[index, report.object_id, report.source]
            if keys != references.keys():
                raise ValueError(f"Mixed candidate/reference tasks differ for {path}: {keys ^ references.keys()}.")

            def score_selection(batch_index, object_id, modality, selected,
                                image_scorer=GroundTruthImageScorer(labels, digests)):
                target = references[batch_index, object_id, modality]
                if modality == "image":
                    if selected is None:
                        return {"correct": False, "evaluation_status": "selection_failed"}
                    return image_scorer.compare(selected, target)
                if modality == "audio":
                    return score_audio_selection(selected, target)
                return score_video_selection(selected, target, ffmpeg=args.ffmpeg)

            yield Experiment(clean.stem, attack, ratio, path, sources, batches, score_selection)


def experiments(args, digests):
    discovered = [(modality, args.data_dir / f"{stem}.json") for modality, stem in MANIFESTS.items()
                  if (args.data_dir / f"{stem}.json").is_file()]
    if not discovered:
        raise ValueError(f"No recognized clean media manifest in {args.data_dir}.")
    if args.reference_input and len(discovered) != 1:
        raise ValueError("An explicit --reference-input requires a directory with one dataset.")

    for modality, clean in discovered:
        local = argparse.Namespace(**vars(args), modality=modality, clean_input=None)
        sources = get_sources(clean)
        prepare = mixed_experiments if modality == "mixed" else conventional_experiments
        for case in prepare(local, clean, sources, digests):
            validate_batches(case.batches, sources, check_files=args.check_only)
            yield case


def evaluate_batch(case, index, groups, consistency):
    for group in groups:
        object_id, modality = group.prepared.key
        selected = str(group.selected.path) if group.selected else None
        scores = [{"source_id": report.source, "candidate_id": report.id,
                   "selection_score": float(group.votes[i]) if group.votes is not None else None,
                   "consistency_score": consistency[report.source].get(group.prepared.key)}
                  for i, report in enumerate(group.prepared.candidates)]
        yield {"batch_index": index, "object": object_id, "modality": modality,
               "selected": selected, "selected_source": group.selected.source if group.selected else None,
               "sources": scores, "errors": group.prepared.errors,
               "evaluation": case.score(index, object_id, modality, selected)}


def run_case(workflow, case, output_dir):
    workflow.reset()
    tasks, batches = [], []
    for index, reports in case.batches.items():
        print(f"{case.dataset} | {case.attack} {case.ratio}% | batch {index}", flush=True)
        tasks.extend(evaluate_batch(case, index, *workflow.process_batch(index, reports, case.sources)))
        batches.append({"batch_index": index, "source_reliability": workflow.get_reliability()})
    correct = sum(task["evaluation"]["correct"] for task in tasks)
    if not tasks:
        raise ValueError(f"No media tasks in {case.path}.")
    per_modality = {}
    for modality in sorted({task["modality"] for task in tasks}):
        matching = [task for task in tasks if task["modality"] == modality]
        passed = sum(task["evaluation"]["correct"] for task in matching)
        per_modality[modality] = {"tasks": len(matching), "correct": passed, "data_acc": passed / len(matching)}
    summary = {"dataset": case.dataset, "attack": case.attack, "pollution_ratio": case.ratio,
               "tasks": len(tasks), "correct": correct, "data_acc": correct / len(tasks),
               "by_modality": per_modality}
    atomic_json(output_dir / case.dataset / f"{case.attack}_{case.ratio}.json", {
        "summary": summary, "manifest": str(case.path), "tasks": tasks, "batches": batches,
    })
    print(f"{case.dataset} | {case.attack} {case.ratio}% | DataAcc {correct}/{len(tasks)}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("decentralized_truth_discovery/examples/outputs/deepseek_agents"))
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
    parser.add_argument("--check-only", action="store_true", help="Validate datasets without DeepSeek or local inference.")
    args = parser.parse_args(argv)
    if args.workers <= 0 or (args.limit_batches is not None and args.limit_batches <= 0):
        parser.error("--workers and --limit-batches must be positive.")
    args.data_dir = args.data_dir.resolve()
    args.ratios = sorted(set(args.ratios))
    args.attack_types = list(dict.fromkeys(args.attack_types))

    digests = ImageDigests()
    if args.check_only:
        count = sum(1 for _ in experiments(args, digests))
        print(f"Validated {count} DeepSeek evaluation cases.", flush=True)
        return
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        parser.error("Set the DEEPSEEK_API_KEY environment variable.")
    device = None if args.device == "auto" else args.device
    tools_factory = partial(make_ours_tools, {
        "use_sbert": False, "local_files_only": args.local_files_only, "clip_model": args.clip_model,
        "chart_model": args.chart_model, "image_device": device, "audio_device": device,
        "beats_checkpoint": args.beats_checkpoint, "video_ffmpeg": args.ffmpeg,
    })
    client_factory = partial(DeepSeekClient, key, model=args.model)
    node_factory = partial(SourceAgent, client_factory, tools_factory)
    summaries = []
    with SourceRuntime(node_factory, workers=args.workers) as agents:
        workflow = OursProcessWorkflow(client_factory(), tools_factory(), agents)
        for case in experiments(args, digests):
            summaries.append(run_case(workflow, case, args.output_dir))
            atomic_json(args.output_dir / "summary.json", {"model": args.model, "cases": summaries})


if __name__ == "__main__":
    main()
