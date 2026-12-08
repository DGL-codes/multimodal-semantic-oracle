"""Generate 50 honest video reports per CDnet or DynTex reference batch."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from decentralized_truth_discovery.examples.dataset_reference import reference_input
from decentralized_truth_discovery.examples.dyntex_video_files import (
    AGENTS, CDNET_DATASET_ID, CRF_RANGE, DEMO, DYN_TEX_DATASET_ID, FPS,
    MAX_BRIGHTNESS_LEVELS, MAX_OFFSET_FRAMES, PACKAGE,
    REFERENCE_FRAMES, RESOLUTIONS, encode_report, find_ffmpeg, link_or_copy,
    load_video_manifest, read_json, video_profile, write_json,
)


def generate(source_dir: Path, output_dir: Path | None, count: int | None,
             seed: int, workers: int, ffmpeg: str) -> Path:
    manifest = source_dir.resolve() / DEMO
    original = reference_input(manifest) or manifest
    data = load_video_manifest(original, AGENTS[:1], count)
    batches = data["job"]["batches"]
    config_path = manifest.with_name("generation_config.json")
    source_config = read_json(config_path) if config_path.is_file() else {}
    dataset_id = source_config.get("dataset_id", DYN_TEX_DATASET_ID)
    if dataset_id not in (DYN_TEX_DATASET_ID, CDNET_DATASET_ID):
        raise ValueError(f"Unsupported video dataset ID: {dataset_id}")
    output = (output_dir or PACKAGE / f"data_agent-50_{dataset_id}-{len(batches)}").resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    honest_batches, recordings = [], {}
    with (TemporaryDirectory(prefix=".video-honest-", dir=output.parent) as temporary,
          ThreadPoolExecutor(max_workers=workers) as pool):
        staging = Path(temporary) / output.name
        for batch in batches:
            index = batch["batchIndex"]
            ref = batch["items"][0]
            source = original.parent / ref["response"]
            link_or_copy(source, staging / "reference" / ref["response"])

            reports, futures, records = [], [], {}
            for agent in AGENTS:
                response = PurePosixPath("videos", agent, source.name).as_posix()
                profile = video_profile(seed, index, agent)
                futures.append(pool.submit(encode_report, ffmpeg, source, staging / response, profile))
                reports.append({**ref, "agent": agent, "response": response})
                records[agent] = {**asdict(profile), "response": response, "frame_count": profile.frame_count,
                                  "brightness_offset": profile.brightness_levels / 255}
            for future in futures:
                future.result()
            honest_batches.append({**batch, "itemCount": len(reports), "items": reports})
            recordings[str(index)] = records
            print(f"Honest batch {index}: wrote {len(reports)} MP4s", flush=True)

        write_json(staging / DEMO, {**data, "job": {**data["job"], "batches": honest_batches}})
        write_json(staging / "reference" / DEMO, data)
        selected_indices = {batch["batchIndex"] for batch in batches}
        write_json(staging / "generation_config.json", {
            "generator": "cdnet_video_honest_variants" if dataset_id == CDNET_DATASET_ID
                         else "dyntex_video_honest_variants",
            "dataset_id": dataset_id, "reference_input": f"reference/{DEMO}",
            "sources": [source for source in source_config.get("sources", [])
                        if source["batchIndex"] in selected_indices],
            "seed": seed, "fps": FPS, "reference_frames": REFERENCE_FRAMES,
            "resolutions": RESOLUTIONS, "crf_range": CRF_RANGE,
            "brightness_levels_range": [-MAX_BRIGHTNESS_LEVELS, MAX_BRIGHTNESS_LEVELS],
            "start_offset_frames_range": [0, MAX_OFFSET_FRAMES], "recordings": recordings,
        })
        staging.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PACKAGE / "data_agent-1_DynTexVideo-10")
    parser.add_argument("--batches", type=int, help="Use the first N reference batches; default: all")
    parser.add_argument("--output-dir", type=Path, help="Default: data_agent-50_<dataset>-<batches>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ffmpeg", help="FFmpeg executable. By default use PATH or imageio-ffmpeg")
    args = parser.parse_args()
    try:
        output = generate(args.source_dir, args.output_dir, args.batches, args.seed,
                          args.workers, find_ffmpeg(args.ffmpeg))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Dataset saved to {output}")


if __name__ == "__main__":
    main()
