"""Build paired num and trend datasets from 50-agent CDnet or DynTex reports."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .dataset_reference import reference_input
from .dyntex_video_files import (
    AGENTS, BAD_RATIOS, CRF_RANGE, DEMO, DYN_TEX_DATASET_ID, FPS, MAX_BRIGHTNESS_LEVELS, MAX_OFFSET_FRAMES, MODES,
    PACKAGE, REFERENCE_FRAMES, RESOLUTIONS, TREND_FRAMES, VideoProfile, choose_trend_windows_and_offsets,
    encode_polluted_report, find_ffmpeg, link_or_copy, load_video_manifest, read_json, reference_frame_luma_means,
    write_json,
)


image_attacks = import_module("decentralized_truth_discovery.data_agent-50_WeatherPicture-300.generate_pic_attacks")
LESS_RELIABLE_SHARE = 0.60


def _load_profile(record: dict, response: str) -> VideoProfile:
    profile = VideoProfile(*(record[name] for name in (
        "width", "height", "crf", "brightness_levels", "start_offset_frames",
    )))
    if (record["response"] != response or (profile.width, profile.height) not in RESOLUTIONS
            or not CRF_RANGE[0] <= profile.crf <= CRF_RANGE[1]
            or abs(profile.brightness_levels) > MAX_BRIGHTNESS_LEVELS
            or not 0 <= profile.start_offset_frames <= MAX_OFFSET_FRAMES):
        raise ValueError(f"Invalid honest generation profile for {response}")
    return profile


def _publish(staging: Path, output: Path, paths: list[Path]) -> None:
    """Publish manifests last and roll back only files created by this invocation."""
    published = []
    try:
        for relative in paths:
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise ValueError(f"Output already exists: {destination}")
            (staging / relative).rename(destination)
            published.append(relative)
    except (OSError, ValueError):
        for relative in reversed(published):
            (output / relative).rename(staging / relative)
        raise


def generate(input_path: Path, output_dir: Path | None, explicit_reference: Path | None,
             ratios: list[int], modes: list[str], seed: int, limit: int | None,
             workers: int, ffmpeg: str) -> Path:
    """从独立无损参考一步编码生成 num（象限互换）与 trend（两段式时序亮度趋势反转）污染数据集。"""
    input_path = input_path.resolve()
    data = load_video_manifest(input_path, AGENTS, limit)
    ref_path = reference_input(input_path, explicit_reference)
    if ref_path is None:
        raise ValueError("Independent reference manifest is required. Pass --reference-input.")
    ref_data = load_video_manifest(ref_path, AGENTS[:1], limit)
    ref_items = {batch["batchIndex"]: batch["items"][0] for batch in ref_data["job"]["batches"]}
    batches = data["job"]["batches"]
    if {(batch["batchIndex"], batch["items"][0]["object"]) for batch in batches} != {
        (index, item["object"]) for index, item in ref_items.items()
    }:
        raise ValueError("The honest dataset and reference manifest must cover the same batch objects")
    config = read_json(input_path.parent / "generation_config.json")
    recordings = config["recordings"]

    if len(set(ratios)) != len(ratios) or len(set(modes)) != len(modes):
        raise ValueError("Pollution ratios and modes must be unique")
    output = (output_dir or input_path.parent).resolve()
    masks = {ratio: image_attacks.malicious_agents_by_batch(
        data, len(AGENTS) * ratio // 100, seed, less_reliable_error_share=LESS_RELIABLE_SHARE,
    ) for ratio in ratios}
    donors = {ratio: image_attacks.paired_clean_sources(data, mask, seed) for ratio, mask in masks.items()}
    variants = {(ratio, mode): f"{ratio}bad_{mode}" for ratio in ratios for mode in modes}
    variant_batches = {key: [] for key in variants}
    records = {key: [] for key in variants}
    trend_windows = {}
    trend_details = {}
    assets = [Path(f"videos_{suffix}") for suffix in variants.values()]
    manifests = [Path(f"video_demo_{suffix}.json") for suffix in variants.values()]
    paths = assets + [Path("attack_metadata") / name for name in manifests] + manifests
    for relative in paths:
        if (output / relative).exists():
            raise ValueError(f"Output already exists: {output / relative}")

    output.mkdir(parents=True, exist_ok=True)
    with (TemporaryDirectory(prefix=".video-attacks-", dir=output) as temporary,
          ThreadPoolExecutor(max_workers=workers) as pool):
        staging = Path(temporary)
        for batch in batches:
            index = batch["batchIndex"]
            key = str(index)
            object_id = batch["items"][0]["object"]
            batch_pairs = {ratio: by_batch[key][object_id] for ratio, by_batch in donors.items()}
            donor_agents = sorted({agent for pairs in batch_pairs.values() for agent in pairs.values()})
            items = {item["agent"]: item for item in batch["items"]}
            reference_file = ref_path.parent / ref_items[index]["response"]
            trend_spec = None
            if "trend" in modes:
                frame_means = reference_frame_luma_means(ffmpeg, reference_file)
                trend_spec = choose_trend_windows_and_offsets(frame_means, seed, index)
                trend_windows[key] = trend_spec["reference_windows_frames"]
                trend_details[key] = trend_spec
            profiles = {agent: _load_profile(recordings[key][agent], items[agent]["response"])
                        for agent in donor_agents}
            with TemporaryDirectory(prefix=".encoded-", dir=staging) as cache_dir:
                cache = Path(cache_dir)
                futures, edited = [], {}
                for agent, profile in profiles.items():
                    donor_name = PurePosixPath(items[agent]["response"]).name
                    for mode in modes:
                        edited[mode, agent] = cache / mode / agent / donor_name
                        # 直接基于无损参考按母本配置单次编码，保证与干净分支编码路径同构。
                        if mode == "trend":
                            assert trend_spec is not None
                            windows = tuple(tuple(w) for w in trend_spec["reference_windows_frames"])
                            offsets = tuple(trend_spec["offset_levels_by_window"])
                            futures.append(pool.submit(
                                encode_polluted_report, ffmpeg, reference_file, edited[mode, agent],
                                profile, mode=mode, trend_windows=windows, trend_offsets=offsets,
                            ))
                        else:
                            futures.append(pool.submit(
                                encode_polluted_report, ffmpeg, reference_file, edited[mode, agent],
                                profile, mode=mode,
                            ))
                for future in futures:
                    future.result()

                for (ratio, mode), suffix in variants.items():
                    variant = (ratio, mode)
                    pairs = batch_pairs[ratio]
                    reports = []
                    for item in batch["items"]:
                        agent = item["agent"]
                        clean_response = PurePosixPath(item["response"])
                        response = PurePosixPath(f"videos_{suffix}", *clean_response.parts[1:]).as_posix()
                        polluted = agent in pairs
                        source_agent = pairs.get(agent, agent)
                        source_response = items[source_agent]["response"]
                        source = edited[mode, source_agent] if polluted else input_path.parent / source_response
                        link_or_copy(source, staging / response)
                        reports.append({**item, "response": response})
                        record = {
                            "batchIndex": index, "object": item["object"], "agent": agent,
                            "response": response, "clean_response": clean_response.as_posix(),
                            "is_polluted": polluted, "source_agent": source_agent, "source_response": source_response,
                        }
                        if polluted:
                            record["polluted_from_reference"] = ref_items[index]["response"]
                            if mode == "trend":
                                assert trend_spec is not None
                                offset = profiles[source_agent].start_offset_frames
                                record["trend_split_second"] = trend_spec["split_second"]
                                record["trend_reference_windows_frames"] = trend_spec["reference_windows_frames"]
                                record["trend_donor_windows_frames"] = [
                                    [max(0, start - offset), end - offset]
                                    for start, end in trend_spec["reference_windows_frames"]
                                ]
                                record["trend_offset_levels_by_window"] = trend_spec["offset_levels_by_window"]
                                record["trend_fade_frames"] = trend_spec["fade_frames"]
                        records[variant].append(record)
                    variant_batches[variant].append({**batch, "items": reports})
            print(f"Polluted batch {index}: wrote {len(variants)} video variants", flush=True)

        for (ratio, mode), suffix in variants.items():
            variant = (ratio, mode)
            name = f"video_demo_{suffix}.json"
            write_json(staging / name, {**data, "job": {**data["job"], "batches": variant_batches[variant]}})
            write_json(staging / "attack_metadata" / name, {
                "dataset_id": config.get("dataset_id", DYN_TEX_DATASET_ID),
                "mode": mode, "bad_ratio": ratio, "seed": seed,
                "reference_input": str(ref_path), "honest_input": str(input_path),
                "source_groups": image_attacks.source_reliability_groups(list(AGENTS), seed),
                "less_reliable_error_share": LESS_RELIABLE_SHARE, "malicious_agents_by_batch": masks[ratio],
                "paired_clean_agents_by_batch": donors[ratio],
                "polluted_encoding_source": "independent_reference_single_pass",
                "num_source_quadrant": "top_left" if mode == "num" else None,
                "num_target_quadrant": "bottom_right" if mode == "num" else None,
                "num_transform": "swap_top_left_bottom_right" if mode == "num" else None,
                "trend_transform": "two_segment_brightness_reversal" if mode == "trend" else None,
                "trend_reference_frames_start_inclusive_end_exclusive": trend_windows if mode == "trend" else {},
                "trend_details_by_batch": trend_details if mode == "trend" else {},
                "ground_truth": records[variant],
            })
        _publish(staging, output, paths)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PACKAGE / "data_agent-50_DynTexVideo-10" / DEMO)
    parser.add_argument("--reference-input", type=Path, help="Default: reference/video_demo.json under the honest dataset")
    parser.add_argument("--bad-ratios", type=int, nargs="+", choices=BAD_RATIOS, default=list(BAD_RATIOS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--output-dir", type=Path, help="Default: the honest dataset directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ffmpeg", help="FFmpeg executable. By default use PATH or imageio-ffmpeg")
    args = parser.parse_args()
    try:
        output = generate(args.input, args.output_dir, args.reference_input, args.bad_ratios,
                          args.modes, args.seed, args.limit_batches, args.workers, find_ffmpeg(args.ffmpeg))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Polluted datasets saved to {output}")


if __name__ == "__main__":
    main()
