"""Evaluate Ours on the generated clean, num and trend MP4 manifests."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

from decentralized_truth_discovery.baselines.image_baselines import atomic_json
from decentralized_truth_discovery.baselines.video_reference_evaluator import VIDEO_THRESHOLD, score_video_selection
from decentralized_truth_discovery.core import SemanticTruthFinder, load_multimodal_dataset
from decentralized_truth_discovery.examples.dataset_reference import reference_input
from decentralized_truth_discovery.examples.dyntex_video_files import BAD_RATIOS, DEMO, MODES, PACKAGE


RATIOS = (0, *BAD_RATIOS)
SUMMARY_COLUMNS = ("method", "attack", "pollution_ratio", "tasks", "correct", "data_acc", "threshold_rgb_rmse")


def _video_batches(path, limit):
    batches = load_multimodal_dataset(path)[:limit]
    if not batches:
        raise ValueError(f"Dataset has no batches: {path}")
    for frames in batches:
        if len(frames) != 5 or frames[3] is not None or any(not frame.empty for frame in frames[:3]):
            raise ValueError(f"Expected an MP4-only comparison dataset: {path}")
    return batches


def _references(path, limit):
    references = {}
    for frames in _video_batches(path, limit):
        video = frames[4]
        for obj, group in video.groupby("object", sort=True):
            key = (video.attrs["batch_index"], obj)
            if len(group) != 1:
                raise ValueError(f"Expected one clean reference MP4 for {key}: {path}")
            reference = Path(group["fact"].iloc[0])
            if not reference.is_file():
                raise FileNotFoundError(reference)
            references[key] = reference
    return references


def _cases(args, references):
    for ratio in sorted(set(args.ratios)):
        attacks = ("clean",) if ratio == 0 else dict.fromkeys(args.attack_types)
        for attack in attacks:
            path = args.data_dir / (DEMO if ratio == 0 else f"video_demo_{ratio}bad_{attack}.json")
            if path.resolve() == args.reference_input:
                raise ValueError(f"A candidate manifest cannot be its own reference: {path}")
            batches = _video_batches(path, args.limit_batches)
            tasks = set()
            for frames in batches:
                video = frames[4]
                for obj, group in video.groupby("object", sort=True):
                    key = (video.attrs["batch_index"], obj)
                    tasks.add(key)
                    if key not in references:
                        raise ValueError(f"Missing independent reference for {key}: {path}")
                    if len(group) != 50:
                        raise ValueError(f"Expected 50 MP4 candidates for {key}: {path}")
                    if str(references[key]) in set(group["fact"]):
                        raise ValueError(f"Candidate and reference reuse the same path for {key}: {path}")
                    if args.check_only:
                        for response in group["fact"]:
                            if not Path(response).is_file():
                                raise FileNotFoundError(response)
            if tasks != references.keys():
                raise ValueError(f"Candidate and reference manifests contain different tasks: {path}")
            yield attack, ratio, path, batches


def _run_case(finder, case, references, args):
    attack, ratio, path, batches = case
    finder.reset()
    tasks = []
    for frames in batches:
        batch_index = frames[4].attrs["batch_index"]
        print(f"ours | {attack} {ratio}% | batch {batch_index} ({len(tasks)}/{len(references)} evaluated)", flush=True)
        video = finder.process_batch(*frames)[-1]
        for obj, group in video.groupby("object", sort=True):
            selected = group["global_truth"].dropna()
            selected = selected.iloc[0] if len(selected) else None
            if selected is not None and selected not in set(group["fact"]):
                raise ValueError(f"Selected an MP4 outside the candidate set for {(batch_index, obj)}")
            reference = references[batch_index, obj]
            tasks.append({"batch_index": batch_index, "object": obj,
                          "selected_video": selected, "reference_video": str(reference),
                          "errors": group.loc[group["video_error"].notna(), ["website", "video_error"]].to_dict("records"),
                          "evaluation": score_video_selection(selected, reference, ffmpeg=args.ffmpeg)})
    correct = sum(task["evaluation"]["correct"] for task in tasks)
    count = len(references)
    summary = dict(zip(SUMMARY_COLUMNS, ("ours", attack, ratio, count, correct, correct / count, VIDEO_THRESHOLD)))
    atomic_json(args.output_dir / "ours" / f"{attack}_{ratio}.json", {
        "summary": summary, "dataset": str(path), "reference_dataset": str(args.reference_input),
        "tasks": tasks,
    })
    return summary


def _write_summary(output_dir, summaries):
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=output_dir, encoding="utf-8", newline="", suffix=".tmp",
                                delete=False) as file:
            temporary = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(summaries)
        temporary.replace(output_dir / "data_accuracy.csv")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _print_summary(summaries, attacks, ratios):
    scores = {(row["attack"], row["pollution_ratio"]): row["data_acc"] for row in summaries}
    for attack in dict.fromkeys(attacks):
        print(f"\n{attack}: DataAcc\nratio       ours")
        for ratio in sorted(set(ratios)):
            value = scores[(attack if ratio else "clean", ratio)]
            print(f"{ratio:>3}%  {value:>9.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PACKAGE / "data_agent-50_CDnet2014Video-10")
    parser.add_argument("--reference-input", type=Path, help="Default: reference/video_demo.json in the dataset.")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "examples/outputs/video_robustness")
    parser.add_argument("--ratios", type=int, nargs="+", choices=RATIOS, default=list(RATIOS))
    parser.add_argument("--attack-types", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--ffmpeg", help="FFmpeg executable for both selection and evaluation.")
    parser.add_argument("--check-only", action="store_true", help="Validate manifest structure and media paths.")
    args = parser.parse_args(argv)
    if args.limit_batches is not None and args.limit_batches < 1:
        parser.error("--limit-batches must be positive.")
    args.data_dir = args.data_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    clean = args.data_dir / DEMO
    args.reference_input = reference_input(clean, args.reference_input)
    if args.reference_input is None or args.reference_input == clean:
        parser.error("An independent reference/video_demo.json or --reference-input is required.")
    references = _references(args.reference_input, args.limit_batches)
    cases = list(_cases(args, references))
    if args.check_only:
        print(f"Checked {len(cases)} datasets and {len(references)} clean MP4 references.")
        return
    finder = SemanticTruthFinder(use_sbert=False, enable_zk_proof=False, video_ffmpeg=args.ffmpeg)
    summaries = []
    for case in cases:
        summaries.append(_run_case(finder, case, references, args))
        _write_summary(args.output_dir, summaries)
    _print_summary(summaries, args.attack_types, args.ratios)


if __name__ == "__main__":
    main()
