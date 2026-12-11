"""比较图片、音频或视频上的 Ours、EqO-RepW 和 SenteTruth。"""

from __future__ import annotations

import argparse
from copy import copy
import csv
from dataclasses import dataclass
import gc
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from decentralized_truth_discovery.baselines.image_baselines import (
    CandidateError, FeatureCache, ImageDigests, atomic_json, digest_json, model_identity, runtime_versions,
)
from decentralized_truth_discovery.examples.dataset_reference import reference_input


PACKAGE = Path(__file__).resolve().parents[1]
METHODS = ("Ours", "EqO-RepW", "SenteTruth")
BASELINE_PACKAGES = {
    "BasicTruth": "basictruth_multimodal",
    "EqO-RepW": "equilibrium_multimodal",
    "SenteTruth": "sentetruth_multimodal",
}
DATA_DIRS = {
    "image": "data_agent-50_WeatherPicture-10",
    "audio": "data_agent-50_MIMIIAudio-10",
    "video": "data_agent-50_CDnet2014Video-10",
}


@dataclass
class Case:
    attack: str
    ratio: int
    path: Path
    frames: list
    original: object


def _image_settings(args):
    from . import compare_image_robustness as image

    args.clip_model = image.local_model_source(args.clip_model, "openai/clip-vit-base-patch32", "clip-vit-base-patch32")
    args.chart_model = image.local_model_source(
        args.chart_model, "PaddlePaddle/PP-Chart2Table_safetensors", "PP-Chart2Table_safetensors",
    )
    args.methods = ("ours",)
    return image


def _prepare_cases(args, digests):
    if args.modality == "image":
        from decentralized_truth_discovery.core.multimodal_data import batch_to_frames

        image = _image_settings(args)
        cases = [
            Case(case["attack"], case["ratio"], case["path"],
                 [batch_to_frames(batch, case["path"].parent)[2] for batch in case["batches"]], case)
            for case in image.prepare_cases(args, digests)
        ]
        return cases, None

    if args.modality == "audio":
        from . import compare_audio_robustness as audio

        clean = args.data_dir / "audio_demo.json"
        args.reference_input = reference_input(clean, args.reference_input) or clean
        references = audio._reference_paths(args.reference_input)
        raw_cases, frame_index = audio._cases(args, references), 3
    else:
        from . import compare_video_robustness as video

        clean = args.data_dir / video.DEMO
        args.reference_input = reference_input(clean, args.reference_input)
        if args.reference_input is None or args.reference_input == clean:
            raise ValueError("Video evaluation requires an independent reference/video_demo.json or --reference-input.")
        references = video._references(args.reference_input, args.limit_batches)
        raw_cases, frame_index = video._cases(args, references), 4
    cases = []
    for original in raw_cases:
        attack, ratio, path, batches = original
        cases.append(Case(attack, ratio, path, [batch[frame_index] for batch in batches], original))
    return cases, references


def _run_ours(args, cases, references, digests):
    # Invoke the original algorithm and evaluation entry points without patching them.
    original_args = copy(args)
    original_args.output_dir = args.output_dir / "original_ours"
    if args.modality == "image":
        import torch

        image = _image_settings(original_args)
        image.validate_model_paths(original_args)
        torch.manual_seed(0)
        config = image.method_config(original_args, "ours")
        cache = FeatureCache(args.cache_dir / "ours", config, digests, refresh=args.refresh)
        selector = image.OursSelector(original_args, cache)
        scores = []
        for case in cases:
            original = case.original
            image.run_case(selector, "ours", original, original_args, config)
            path = image.result_path(original_args.output_dir, "ours", original)
            signature = digest_json({"data": original["signature"], "method": config})
            checkpoint = image.load_checkpoint(path, signature)
            if checkpoint is None or checkpoint["run_status"] != "complete":
                raise RuntimeError(f"Ours selection checkpoint is incomplete: {path}")
            scorer = image.GroundTruthImageScorer(original["ground_truth"], digests)
            image.score_case(checkpoint, original["reference"], scorer, path)
            scores.append((sum(task["correct"] for task in checkpoint["tasks"]), len(checkpoint["tasks"])))
        return scores

    if args.modality == "audio":
        from . import compare_audio_robustness as audio

        selector = audio._make_selector("ours", original_args)
        summaries = [audio._run_case("ours", selector, case.original, references, original_args) for case in cases]
    else:
        from . import compare_video_robustness as video

        finder = video.SemanticTruthFinder(use_sbert=False, enable_zk_proof=False, video_ffmpeg=args.ffmpeg)
        summaries = [video._run_case(finder, case.original, references, original_args) for case in cases]
    return [(row["correct"], row["tasks"]) for row in summaries]


def _make_baseline(method, args, digests, *, inference=None):
    package = f"decentralized_truth_discovery.baselines.{BASELINE_PACKAGES[method]}"
    if args.modality == "image":
        images = import_module(f"{package}.chart_images")
        extractor = images.ClipChartTableExtractor(
            clip_model=args.clip_model, chart_model=args.chart_model,
            device=args.device, local_files_only=args.local_files_only,
        )
        if inference is not None:
            extractor.inference = inference.image_for(extractor)
        cache = FeatureCache(args.cache_dir / method, {
            "schema": 1, "kind": "chart-features", "device": args.device, "runtime": runtime_versions(),
            "clip": model_identity(args.clip_model), "chart": model_identity(args.chart_model),
            "implementation": [digests(images.__file__), digests(Path(images.__file__).with_name("chart_tables.py"))],
        }, digests, refresh=args.refresh)

        class CachedChartFeatures:
            def extract(self, path):
                def compute(path):
                    try:
                        features = extractor.extract(path)
                    except images.ChartDataError as exc:
                        raise CandidateError(str(exc)) from exc
                    vector = np.asarray(features.vector, dtype=float)
                    norm = np.linalg.norm(vector)
                    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
                        raise CandidateError("Invalid image embedding.")
                    return {"vector": vector.tolist(), "table": features.table}

                try:
                    payload = cache.get(path, compute)
                except CandidateError as exc:
                    raise images.ChartDataError(str(exc)) from exc
                table = images.parse_chart_table(payload["table"])
                return images.ChartFeatures(
                    np.array(payload["vector"]), table.coordinates, table.values, payload["table"], table,
                )

        frontend = images.ChartImageAggregator(extractor=CachedChartFeatures())
    elif args.modality == "audio":
        audio = import_module(f"{package}.audio_recordings")
        extractor = audio.BeatsAudioExtractor(args.beats_checkpoint, args.device)
        if not extractor.checkpoint.is_file():
            raise FileNotFoundError(f"BEATs checkpoint not found: {extractor.checkpoint}")
        cache = FeatureCache(args.cache_dir / method, {
            "schema": 1, "kind": "beats-embedding", "device": args.device, "runtime": runtime_versions(),
            "checkpoint": digests(extractor.checkpoint),
            "implementation": [digests(audio.__file__), digests(Path(audio.__file__).with_name("audio_features.py"))],
        }, digests, refresh=args.refresh)
        model_embedding = None if inference is None else inference.audio_for(extractor, audio.AudioDataError)

        class CachedBeats(audio.BeatsAudioExtractor):
            def embedding(self, path, waveform):
                compute = model_embedding or super().embedding
                return np.asarray(cache.get(path, lambda _: compute(path, waveform).tolist()))

        frontend = audio.AudioAggregator(extractor=CachedBeats(extractor.checkpoint, args.device))
    else:
        video = import_module(f"{package}.video_recordings")
        frontend = video.VideoAggregator(ffmpeg=args.ffmpeg)

    selector = import_module(f"{package}.selector")
    if method == "BasicTruth":
        return selector.BasicTruthSelector(frontend, digests)
    if method == "EqO-RepW":
        return selector.EquilibriumSelector(frontend)
    return selector.SenteTruthSelector(frontend)


def _evaluate(args, case, references, digests):
    if args.modality == "image":
        from .compare_image_robustness import GroundTruthImageScorer

        original = case.original
        scorer = GroundTruthImageScorer(original["ground_truth"], digests)
        tasks = {(task["batch_index"], task["object"]): task for task in original["reference"]["tasks"]}

        def score(key, selected):
            reference = tasks[key]
            if selected is None:
                return {"correct": False, "evaluation_status": "selection_failed"}
            return scorer.compare(selected, reference)

        return score
    if args.modality == "audio":
        from decentralized_truth_discovery.baselines.audio_reference_evaluator import score_audio_selection

        return lambda key, selected: score_audio_selection(selected, references[key])
    from decentralized_truth_discovery.baselines.video_reference_evaluator import score_video_selection

    return lambda key, selected: score_video_selection(selected, references[key], ffmpeg=args.ffmpeg)


def _run_baseline_case(method, selector, args, case, references, digests):
    selector.reset()
    evaluate = _evaluate(args, case, references, digests)
    tasks = []
    for frame in case.frames:
        batch_index = int(frame["batch_index"].iloc[0])
        print(f"{method} | {case.attack} {case.ratio}% | batch {batch_index}", flush=True)
        selections = selector.process_batch(frame)
        for obj, reports in frame.groupby("object", sort=True):
            detail = selections[obj]
            selected = detail["selected"]
            if selected is not None and selected not in set(reports["fact"]):
                raise ValueError(f"{method} selected a file outside the candidate set for {(batch_index, obj)}.")
            if method == "EqO-RepW":
                detail = {**detail, f"selected_{args.modality}": selected}
            tasks.append({
                "batch_index": batch_index, "object": obj, **detail,
                "evaluation": evaluate((batch_index, obj), selected),
            })
    correct = sum(task["evaluation"]["correct"] for task in tasks)
    output = args.output_dir / method / f"{case.attack}_{case.ratio}.json"
    atomic_json(output, {"method": method, "modality": args.modality, "dataset": str(case.path),
                         "correct_tasks": correct, "total_tasks": len(tasks), "tasks": tasks})
    return correct, len(tasks)


def _print_summary(attack_types, ratios, methods, scores_by_case):
    widths = [max(12, len(method)) for method in methods]
    header = "  ".join([f"{'ratio':>5}", *(f"{method:>{width}}" for method, width in zip(methods, widths))])
    for attack in attack_types:
        lines = [f"\n{attack}: DataAcc", header]
        for ratio in ratios:
            scores = scores_by_case.get((attack, ratio))
            if scores is None and ratio == 0:
                scores = scores_by_case.get(("clean", ratio))
            values = [f"{score:.4f}" for score in scores] if scores is not None else ["pending"] * len(methods)
            cells = [f"{value:>{width}}" for value, width in zip(values, widths)]
            lines.append("  ".join([f"{ratio:>4}%", *cells]))
        print("\n".join(lines), flush=True)


def _write_comparison(args, cases, results):
    path = args.output_dir / "data_accuracy.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    methods = tuple(results)
    fields = ("modality", "attack", "pollution_ratio", "total_tasks", *methods)
    scores_by_case = {}
    try:
        with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8-sig", newline="", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(fields)
            for index, case in enumerate(cases):
                counts = [scores[index] for scores in results.values()]
                total = counts[0][1]
                if total <= 0 or any(count != total for _, count in counts):
                    raise ValueError(f"Methods evaluated different task counts for {case.path}.")
                scores = [correct / total for correct, _ in counts]
                scores_by_case[case.attack, case.ratio] = scores
                writer.writerow((args.modality, case.attack, case.ratio, total, *(f"{score:.8f}" for score in scores)))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _print_summary(args.attack_types, args.ratios, methods, scores_by_case)
    print(f"DataAcc comparison saved to {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=tuple(DATA_DIRS))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--reference-input", type=Path)
    parser.add_argument("--clean-input", type=Path, help="Image clean manifest.")
    parser.add_argument("--ratios", nargs="+", type=int, default=list(range(0, 51, 10)))
    parser.add_argument("--attack-types", nargs="+", choices=("num", "trend"), default=["num", "trend"])
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--chart-model", default="PaddlePaddle/PP-Chart2Table_safetensors")
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--methods", dest="comparison_methods", nargs="+", choices=(*METHODS, "BasicTruth"),
                        default=METHODS, help="指定运行的方法，默认运行三种方法。")
    parser.add_argument("--include-basictruth", action="store_true", help="额外输出在线 BasicTruth。")
    parser.add_argument("--check-only", action="store_true", help="Validate requested datasets without inference.")
    args = parser.parse_args(argv)
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive.")
    if args.clean_input is not None and args.modality != "image":
        parser.error("--clean-input applies only to the image comparison.")
    allowed_ratios = range(101) if args.modality == "image" else range(0, 51, 10)
    if any(ratio not in allowed_ratios for ratio in args.ratios):
        parser.error("Invalid --ratios value for the selected modality.")

    args.data_dir = (args.data_dir or PACKAGE / DATA_DIRS[args.modality]).resolve()
    args.output_dir = (args.output_dir or PACKAGE / "examples/outputs/eqo_truth_methods" / args.modality).resolve()
    args.cache_dir = (args.cache_dir or args.output_dir / "cache").resolve()
    args.ratios = sorted(set(args.ratios))
    args.attack_types = list(dict.fromkeys(args.attack_types))

    digests = ImageDigests()
    cases, references = _prepare_cases(args, digests)
    if args.check_only:
        print(f"Validated {len(cases)} {args.modality} dataset cases.", flush=True)
        return
    import torch

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    methods = list(dict.fromkeys(args.comparison_methods))
    if args.include_basictruth and "BasicTruth" not in methods:
        methods.append("BasicTruth")
    results = {}
    for method in methods:
        if method == "Ours":
            results[method] = _run_ours(args, cases, references, digests)
            continue
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        selector = _make_baseline(method, args, digests)
        results[method] = [_run_baseline_case(method, selector, args, case, references, digests) for case in cases]
        del selector
    _write_comparison(args, cases, results)


if __name__ == "__main__":
    main()
