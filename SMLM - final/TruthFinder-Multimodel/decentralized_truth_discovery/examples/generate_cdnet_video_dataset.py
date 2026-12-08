"""Build one 10-second playback reference per consecutive CDnet 2014 frame window."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby, zip_longest
from pathlib import Path, PurePosixPath
import random
import re
from tempfile import TemporaryDirectory

from .dyntex_video_files import (
    AGENTS, CDNET_DATASET_ID, DEMO, FPS, PACKAGE, REFERENCE_FRAMES,
    encode_frame_reference, find_ffmpeg, write_json,
)


SCENES = {
    "dynamicBackground": {
        "fountain01": "喷泉", "fountain02": "喷泉", "boats": "船只与水面",
        "canoe": "独木舟与水面", "fall": "树叶与林间道路", "overpass": "高架道路与植被",
    },
    "badWeather": {
        "blizzard": "暴雪中的道路", "skating": "户外滑冰",
        "snowFall": "降雪中的道路", "wetSnow": "湿雪中的街道",
    },
    "intermittentObjectMotion": {
        "abandonedBox": "行人放置箱子的场景", "parking": "停车场", "sofa": "室内沙发区域",
        "streetLight": "路灯下的道路", "tramstop": "电车站", "winterDriveway": "冬季车道",
    },
    "baseline": {
        "highway": "高速公路车流", "office": "办公室", "pedestrians": "行人通道", "PETS2006": "行人活动",
    },
    "shadow": {
        "backdoor": "后门通道", "bungalows": "住宅区道路", "busStation": "公交车站",
        "cubicle": "办公室工位", "peopleInShade": "阴影下的行人", "copyMachine": "复印机区域",
    },
    "nightVideos": {
        "bridgeEntry": "夜间桥入口", "busyBoulvard": "夜间繁忙街道", "fluidHighway": "夜间高速车流",
        "streetCornerAtNight": "夜间街角", "tramStation": "夜间电车站", "winterStreet": "冬季夜间街道",
    },
    "turbulence": {
        "turbulence0": "空气扰动下的远景", "turbulence1": "空气扰动下的远景",
        "turbulence2": "空气扰动下的远景", "turbulence3": "空气扰动下的远景",
    },
}
DEFAULT_CATEGORIES = tuple(SCENES)
FRAME_NAME = re.compile(r"(in)([0-9]{6})(\.jpg)", re.IGNORECASE)


@dataclass(frozen=True)
class FrameClip:
    category: str
    sequence: str
    label: str
    pattern: Path
    first: int

    @property
    def last(self) -> int:
        return self.first + REFERENCE_FRAMES - 1


def _frame_windows(folder: Path) -> list[tuple[Path, int]]:
    numbers = []
    patterns = set()
    for path in folder.iterdir():
        name = FRAME_NAME.fullmatch(path.name)
        if name and path.is_file():
            numbers.append(int(name[2]))
            patterns.add(f"{name[1]}%06d{name[3]}")
    if not numbers:
        return []
    if len(patterns) != 1:
        raise ValueError(f"Mixed frame name patterns in {folder}")
    pattern = folder / next(iter(patterns))
    windows = []
    # Split at gaps before taking disjoint windows, so a missing JPG cannot shift a later clip.
    for _, group in groupby(enumerate(sorted(numbers)), key=lambda pair: pair[1] - pair[0]):
        run = [number for _, number in group]
        for first in range(run[0], run[-1] - REFERENCE_FRAMES + 2, REFERENCE_FRAMES):
            windows.append((pattern, first))
    return windows


def select_clips(source_dir: Path, categories: tuple[str, ...], seed: int) -> list[FrameClip]:
    if not source_dir.is_dir():
        raise ValueError(f"CDnet extraction directory does not exist: {source_dir}")
    if len(set(categories)) != len(categories) or set(categories) - SCENES.keys():
        raise ValueError("--categories must contain unique known CDnet categories")
    category_names = {name.casefold(): name for name in categories}
    scene_info = {scene.casefold(): (category, label) for category, scenes in SCENES.items()
                  for scene, label in scenes.items()}
    grouped = defaultdict(list)
    seen_scenes = set()
    folders = [source_dir] if source_dir.name.casefold() == "input" else sorted(source_dir.rglob("input"))
    for folder in folders:
        if not folder.is_dir():
            continue
        sequence = folder.parent.name
        known_category, label = scene_info.get(sequence.casefold(), (None, sequence))
        category = category_names.get(folder.parent.parent.name.casefold(), known_category)
        if category not in categories or not re.fullmatch(r"[A-Za-z0-9_-]+", sequence):
            continue
        key = (category, sequence.casefold())
        if key in seen_scenes:
            raise ValueError(f"Duplicate CDnet sequence {category}/{sequence}. Use one extracted dataset root.")
        seen_scenes.add(key)
        clips = [FrameClip(category, sequence, label, pattern, first) for pattern, first in _frame_windows(folder)]
        if clips:
            random.Random(f"cdnet:clip:{seed}:{category}:{sequence.casefold()}").shuffle(clips)
            grouped[category].append(clips)

    by_category = []
    for category in categories:
        sequences = grouped[category]
        random.Random(f"cdnet:scene:{seed}:{category}").shuffle(sequences)
        by_category.append([clip for row in zip_longest(*sequences) for clip in row if clip is not None])
    return [clip for row in zip_longest(*by_category) for clip in row if clip is not None]


def build_dataset(source_dir: Path, output_dir: Path, count: int, seed: int,
                  categories: tuple[str, ...], ffmpeg: str) -> Path:
    if count < 1:
        raise ValueError("--batches must be positive")
    if output_dir.exists():
        raise ValueError(f"Output already exists: {output_dir}")
    source_dir = source_dir.resolve()
    clips = select_clips(source_dir, categories, seed)
    if len(clips) < count:
        raise ValueError(f"Found {len(clips)} non-overlapping {REFERENCE_FRAMES}-frame windows, need {count}. "
                         "Check --source-dir and extract the full CDnet dataset for larger runs.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    batches, sources = [], []
    with TemporaryDirectory(prefix=".cdnet-reference-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / output_dir.name
        for index, clip in enumerate(clips[:count], 1):
            suffix = f"{clip.category}_{clip.sequence}_{clip.first:06d}-{clip.last:06d}"
            response = PurePosixPath("videos", AGENTS[0], f"{suffix}.mp4").as_posix()
            encode_frame_reference(ffmpeg, clip.pattern, clip.first, staging / response)
            description = f"请提交 {clip.sequence} 号摄像头拍摄的{clip.label}视频（第 {clip.first} 至 {clip.last} 帧）。"
            batches.append({"batchIndex": index, "itemCount": 1, "items": [
                {"agent": AGENTS[0], "object": description, "response": response},
            ]})
            sources.append({
                "batchIndex": index, "category": clip.category, "sequence_id": clip.sequence,
                "capture_group": f"{clip.category}/{clip.sequence}", "scene_label": clip.label,
                "source_frame_pattern": clip.pattern.relative_to(source_dir).as_posix(),
                "first_source_frame": clip.first, "last_source_frame_inclusive": clip.last,
                "response": response,
            })
            if index % 10 == 0 or index == count:
                print(f"Exported {index}/{count} CDnet reference clips", flush=True)
        write_json(staging / DEMO, {"job": {"batches": batches}})
        write_json(staging / "generation_config.json", {
            "dataset": "CDnet 2014", "dataset_id": CDNET_DATASET_ID, "seed": seed,
            "fps": FPS, "fps_is_playback_rate": True, "reference_frames": REFERENCE_FRAMES,
            "reference_crf": 0, "camera_id_is_sequence_id": True,
            "categories": categories, "available_windows": len(clips),
            "batches_by_category": dict(Counter(source["category"] for source in sources)),
            "sources": sources,
        })
        staging.rename(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Root of extracted CDnet folders")
    parser.add_argument("--batches", type=int, required=True)
    parser.add_argument("--categories", nargs="+", choices=DEFAULT_CATEGORIES, default=DEFAULT_CATEGORIES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Default: data_agent-1_CDnet2014Video-<batches>")
    parser.add_argument("--ffmpeg", help="FFmpeg executable. By default use PATH or imageio-ffmpeg")
    args = parser.parse_args()
    output = args.output or PACKAGE / f"data_agent-1_{CDNET_DATASET_ID}-{args.batches}"
    try:
        result = build_dataset(args.source_dir, output.resolve(), args.batches, args.seed,
                               tuple(args.categories), find_ffmpeg(args.ffmpeg))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Dataset saved to {result}")


if __name__ == "__main__":
    main()
