"""Compare WAV selection methods on the MIMII clean/num/trend datasets."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np

from decentralized_truth_discovery.baselines.audio_baselines import (
    AudioConsensusSelector, EBindAudioEncoder, LANGUAGEBIND_AUDIO_MODEL, LanguageBindAudioEncoder,
)
from decentralized_truth_discovery.baselines.audio_reference_evaluator import AUDIO_THRESHOLD_DB, score_audio_selection
from decentralized_truth_discovery.baselines.ebind_image_encoder import EBIND_MODEL
from decentralized_truth_discovery.baselines.image_baselines import (
    FeatureCache, ImageDigests, QWEN_MODEL, atomic_json, model_identity, runtime_versions,
)
from decentralized_truth_discovery.baselines.qwen_audio_selector import QwenAudioSelector
from decentralized_truth_discovery.core import SemanticTruthFinder, load_multimodal_dataset
from decentralized_truth_discovery.core.audio_recordings import BeatsAudioExtractor
from decentralized_truth_discovery.examples.dataset_reference import reference_input


PACKAGE = Path(__file__).resolve().parents[1]
MODEL_ROOT = PACKAGE.parents[1]
METHODS = ("ours", "languagebind", "ebind", "qwen")
RATIOS = (0, 10, 20, 30, 40, 50)
SUMMARY_COLUMNS = ("method", "attack", "pollution_ratio", "tasks", "correct", "data_acc", "threshold_db")


def _model_source(value, folder, official):
    if value is not None:
        path = Path(value)
        return path if path.is_absolute() or path.is_dir() else value
    return folder if folder.is_dir() else official


def _file_identity(path):
    if path is None:
        return None
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


class CachedBeatsExtractor(BeatsAudioExtractor):
    def embedding(self, path, x):
        compute = super().embedding
        return np.asarray(self.cache.get(path, lambda _: compute(path, x).tolist()))


def _make_selector(method, args):
    if method == "qwen":
        source = _model_source(args.qwen_model, MODEL_ROOT / "image-models/Qwen2.5-Omni-3B", QWEN_MODEL)
        return QwenAudioSelector(source, args.device, args.local_files_only)

    namespace = {"method": method, "device": args.device, "versions": runtime_versions()}
    digests = ImageDigests()
    for file in ("core/audio_features.py", "core/audio_recordings.py", "baselines/audio_baselines.py"):
        namespace[file] = digests(PACKAGE / file)
    if method == "ours":
        encoder = CachedBeatsExtractor(args.beats_checkpoint, args.device)
        namespace["checkpoint"] = _file_identity(encoder.checkpoint)
    elif method == "languagebind":
        source = _model_source(args.languagebind_model, MODEL_ROOT / "audio-models/LanguageBind_Audio", LANGUAGEBIND_AUDIO_MODEL)
        encoder = LanguageBindAudioEncoder(source, args.device, args.local_files_only)
        namespace["source"] = model_identity(str(source))
    else:
        source = _model_source(args.ebind_model, MODEL_ROOT / "image-models/ebind-audio-vision", EBIND_MODEL)
        local = MODEL_ROOT / "audio-models/ImageBind/model.safetensors"
        backbone = args.imagebind_checkpoint or (local if local.is_file() else None)
        encoder = EBindAudioEncoder(source, backbone, args.device, args.local_files_only)
        namespace.update(source=model_identity(str(source)), backbone=_file_identity(backbone))
    cache = FeatureCache(args.output_dir / "cache", namespace, digests, refresh=args.refresh)
    if method == "ours":
        encoder.cache = cache
        return SemanticTruthFinder(use_sbert=False, audio_extractor=encoder, enable_zk_proof=False)
    return AudioConsensusSelector(encoder, cache)


def _read_audio_batches(path, limit):
    batches = load_multimodal_dataset(path)
    if limit is not None:
        batches = batches[:limit]
    if not batches:
        raise ValueError(f"Dataset has no batches: {path}")
    for frames in batches:
        if len(frames) != 4 or any(not frame.empty for frame in frames[:3]):
            raise ValueError(f"Expected a WAV-only comparison dataset: {path}")
    return batches


def _reference_paths(path):
    references = {}
    for frames in _read_audio_batches(path, None):
        audio = frames[3]
        index = audio.attrs["batch_index"]
        for obj, group in audio.groupby("object", sort=True):
            clean = group.loc[group["website"] == "agent-1", "fact"]
            if len(clean) != 1 or not Path(clean.iloc[0]).is_file():
                raise ValueError(f"Expected a clean agent-1 WAV for batch {index}, task {obj!r}: {path}")
            references[index, obj] = Path(clean.iloc[0])
    return references


def _cases(args, references):
    cases = []
    expected_batches = set(sorted({index for index, _ in references})[:args.limit_batches])
    expected_tasks = {key for key in references if key[0] in expected_batches}
    for ratio in sorted(set(args.ratios)):
        attacks = ("clean",) if ratio == 0 else tuple(dict.fromkeys(args.attack_types))
        for attack in attacks:
            suffix = "" if ratio == 0 else f"_{ratio}bad_{attack}"
            path = args.data_dir / f"audio_demo{suffix}.json"
            batches = _read_audio_batches(path, args.limit_batches)
            tasks = set()
            for frames in batches:
                audio = frames[3]
                index = audio.attrs["batch_index"]
                for obj, group in audio.groupby("object"):
                    tasks.add((index, obj))
                    if (index, obj) not in references:
                        raise ValueError(f"Missing clean reference for batch {index}, task {obj!r}")
                    if len(group) != 50:
                        raise ValueError(f"Expected 50 candidates for batch {index}, task {obj!r}: {path}")
                    if args.check_only:
                        for response in group["fact"]:
                            if not Path(response).is_file():
                                raise FileNotFoundError(response)
            if tasks != expected_tasks:
                raise ValueError(f"Dataset and clean reference have different tasks: {path}")
            cases.append((attack, ratio, path, batches))
    return cases


def _select_case(method, selector, batches, attack, ratio):
    if method == "ours":
        selector.reset()
    tasks = []
    for frames in batches:
        audio = frames[3]
        batch_index = audio.attrs["batch_index"]
        output = selector.process_batch(*frames)[3] if method == "ours" else None
        for obj, group in audio.groupby("object", sort=True):
            paths = [Path(path) for path in group.sort_values("website")["fact"]]
            if output is None:
                detail = selector.select(paths, batch_index=batch_index, object_id=obj)
            else:
                rows = output.loc[output["object"] == obj]
                selected = rows["global_truth"].dropna()
                detail = {
                    "selected_audio": selected.iloc[0] if len(selected) else None,
                    "errors": rows.loc[rows["audio_error"].notna(), ["website", "audio_error"]].to_dict("records"),
                }
            if detail["selected_audio"] is not None and Path(detail["selected_audio"]) not in paths:
                raise ValueError(f"Method selected a WAV outside the current candidate set: {detail['selected_audio']}")
            tasks.append({"batch_index": batch_index, "object": obj, **detail})
        print(f"{method} | {attack} {ratio}% | selected batch {batch_index}", flush=True)
    return tasks


def _run_case(method, selector, case, references, args):
    attack, ratio, path, batches = case
    print(f"{method} | {attack} {ratio}% | processing {len(batches)} batches on {args.device}", flush=True)
    tasks = _select_case(method, selector, batches, attack, ratio)
    for task in tasks:
        reference = references[task["batch_index"], task["object"]]
        task["reference_audio"] = str(reference)
        task["evaluation"] = score_audio_selection(task["selected_audio"], reference)
    correct = sum(task["evaluation"]["correct"] for task in tasks)
    summary = dict(zip(SUMMARY_COLUMNS, (method, attack, ratio, len(tasks), correct,
                                        correct / len(tasks), AUDIO_THRESHOLD_DB)))
    atomic_json(args.output_dir / method / f"{attack}_{ratio}.json", {
        "summary": summary, "dataset": str(path), "reference_dataset": str(args.reference_input),
        "tasks": tasks,
    })
    print(f"{method} | {attack} {ratio}% | DataAcc {correct}/{len(tasks)} ({summary['data_acc']:.1%})", flush=True)
    return summary


def _write_summary(output_dir, summaries):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=output_dir, encoding="utf-8", newline="", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(summaries)
        temporary.replace(output_dir / "data_accuracy.csv")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _print_summary(summaries, attack_types, ratios):
    scores = {(row["attack"], row["pollution_ratio"], row["method"]): row["data_acc"]
              for row in summaries}
    for attack in dict.fromkeys(attack_types):
        print(f"\n{attack}: DataAcc", flush=True)
        print("ratio  " + "  ".join(f"{method:>12}" for method in METHODS), flush=True)
        for ratio in sorted(set(ratios)):
            scores_for_ratio = [scores.get(("clean" if ratio == 0 else attack, ratio, method))
                                for method in METHODS]
            values = [f"{score:12.4f}" if score is not None else f"{'pending':>12}"
                      for score in scores_for_ratio]
            print(f"{ratio:>3}%   " + "  ".join(values), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PACKAGE / "data_agent-50_MIMIIAudio-10")
    parser.add_argument("--reference-input", type=Path, help="Original reference JSON. Defaults to the dataset's reference manifest.")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "examples/outputs/audio_robustness")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--ratios", type=int, nargs="+", choices=RATIOS, default=list(RATIOS))
    parser.add_argument("--attack-types", nargs="+", choices=("num", "trend"), default=["num", "trend"])
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--beats-checkpoint", type=Path)
    parser.add_argument("--languagebind-model")
    parser.add_argument("--ebind-model")
    parser.add_argument("--imagebind-checkpoint", type=Path)
    parser.add_argument("--qwen-model")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Recompute cached selection embeddings.")
    args = parser.parse_args(argv)
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive.")
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    clean_input = args.data_dir / "audio_demo.json"
    args.reference_input = reference_input(clean_input, args.reference_input) or clean_input
    references = _reference_paths(args.reference_input)
    cases = _cases(args, references)
    if args.check_only:
        print(f"Checked {len(cases)} datasets and their clean WAV references.", flush=True)
        return
    if args.device == "auto":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    summaries = []
    for method in dict.fromkeys(args.methods):
        selector = _make_selector(method, args)
        for case in cases:
            summaries.append(_run_case(method, selector, case, references, args))
            _write_summary(args.output_dir, summaries)
        del selector
    _print_summary(summaries, args.attack_types, args.ratios)


if __name__ == "__main__":
    main()
