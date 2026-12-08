#!/usr/bin/env python3
"""Build agent-1 reference batches from MIMII public 1.0 normal recordings.

Example: python -m decentralized_truth_discovery.examples.generate_mimii_audio_dataset
    --source-dir <MIMII directory> --batches 10
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import cycle, islice
import json
from pathlib import Path, PurePosixPath
import random
import re
from tempfile import TemporaryDirectory
import wave
from zipfile import BadZipFile, ZipFile


PACKAGE = Path(__file__).resolve().parents[1]
MACHINES = {"fan": "风扇", "pump": "水泵", "valve": "阀门", "slider": "滑轨"}
SOURCE_CHANNELS = 8
CHANNEL_NUMBER = 1
SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
DURATION_SECONDS = 10
FRAME_COUNT = SAMPLE_RATE * DURATION_SECONDS
DEVICE_DIRECTORY = re.compile(r"id_([0-9]+)")


@dataclass(frozen=True)
class Clip:
    machine: str
    device_id: str
    source_path: str
    archive: ZipFile | None = None

    @property
    def segment(self) -> str:
        return PurePosixPath(self.source_path).stem

    @property
    def device(self) -> str:
        return f"{self.machine}-{self.device_id}"


def discover_clips(source_dir: Path, machine: str, stack: ExitStack) -> list[Clip]:
    archive_path = source_dir / f"6_dB_{machine}.zip"
    if archive_path.is_file():
        archive = stack.enter_context(ZipFile(archive_path))
        clips = []
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if len(parts) < 4 or parts[-4] != machine or parts[-2] != "normal":
                continue
            device = DEVICE_DIRECTORY.fullmatch(parts[-3])
            if device and re.fullmatch(r"[0-9]+\.wav", parts[-1], re.IGNORECASE):
                clips.append(Clip(machine, device[1], member.filename, archive))
    else:
        folders = (
            source_dir / "6dB" / machine,
            source_dir / f"6_dB_{machine}" / machine,
            source_dir / machine,
        )
        folder = next((path for path in folders if path.is_dir()), None)
        if folder is None:
            raise ValueError(f"Missing {archive_path.name} or extracted +6 dB folder for {machine} in {source_dir}")
        clips = []
        for path in folder.glob("id_*/normal/*.wav"):
            device = DEVICE_DIRECTORY.fullmatch(path.parent.parent.name)
            if path.is_file() and device and path.stem.isascii() and path.stem.isdigit():
                clips.append(Clip(machine, device[1], path.relative_to(source_dir).as_posix()))

    keys = [(clip.device_id, clip.segment) for clip in clips]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate device/segment identifiers in the {machine} input")
    return sorted(clips, key=lambda clip: (clip.device_id, clip.segment))


def select_clips(source_dir: Path, batch_count: int, seed: int, stack: ExitStack) -> list[Clip]:
    by_machine = {}
    order = list(islice(cycle(MACHINES), batch_count))
    for machine, needed in Counter(order).items():
        clips = discover_clips(source_dir, machine, stack)
        if len(clips) < needed:
            raise ValueError(f"{machine}: found {len(clips)} normal recordings, need {needed}")
        random.Random(f"mimii:{seed}:{machine}").shuffle(clips)
        by_machine[machine] = iter(clips)
    return [next(by_machine[machine]) for machine in order]


def extract_mono(clip: Clip, source_dir: Path, target: Path) -> None:
    stream = clip.archive.open(clip.source_path) if clip.archive else (source_dir / clip.source_path).open("rb")
    try:
        with stream, wave.open(stream, "rb") as source:
            expected = (SOURCE_CHANNELS, SAMPLE_WIDTH, SAMPLE_RATE, FRAME_COUNT)
            actual = (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes())
            if actual != expected:
                raise ValueError(f"Expected PCM (channels, bytes per sample, Hz, frames) = {expected}, got {actual}")
            pcm = source.readframes(FRAME_COUNT)
            stride = SOURCE_CHANNELS * SAMPLE_WIDTH
            if len(pcm) != FRAME_COUNT * stride:
                raise ValueError("Truncated PCM data")
    except (ValueError, wave.Error, EOFError, BadZipFile) as exc:
        raise ValueError(f"Invalid MIMII WAV {clip.source_path}: {exc}") from exc

    # Copy both bytes of the chosen 16-bit sample in each interleaved PCM frame.
    start = (CHANNEL_NUMBER - 1) * SAMPLE_WIDTH
    samples = bytearray(FRAME_COUNT * SAMPLE_WIDTH)
    for byte_index in range(SAMPLE_WIDTH):
        samples[byte_index::SAMPLE_WIDTH] = pcm[start + byte_index::stride]
    with wave.open(str(target), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(SAMPLE_WIDTH)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(samples)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_dataset(source_dir: Path, output_dir: Path, batch_count: int, seed: int) -> None:
    if not source_dir.is_dir():
        raise ValueError(f"MIMII source directory does not exist: {source_dir}")
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}. Choose a new --output.")

    with ExitStack() as stack:
        clips = select_clips(source_dir, batch_count, seed, stack)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary = stack.enter_context(TemporaryDirectory(prefix=".mimii-", dir=output_dir.parent))
        staging = Path(temporary) / output_dir.name
        (staging / "audios" / "agent-1").mkdir(parents=True)
        batches, sources = [], []

        for index, clip in enumerate(clips, 1):
            response = f"audios/agent-1/{clip.device}_{clip.segment}.wav"
            extract_mono(clip, source_dir, staging / response)
            description = f"请提交{MACHINES[clip.machine]}设备 {clip.device} 的录音片段 {clip.segment}（时长 10 秒）。"
            batches.append({
                "batchIndex": index,
                "itemCount": 1,
                "items": [{"agent": "agent-1", "object": description, "response": response}],
            })
            sources.append({
                "batchIndex": index,
                "machine": clip.machine,
                "device_id": clip.device_id,
                "source_archive": Path(clip.archive.filename).name if clip.archive else None,
                "source_path": clip.source_path,
                "response": response,
            })
            if index % 25 == 0 or index == batch_count:
                print(f"Extracted {index}/{batch_count} mono WAVs", flush=True)

        write_json(staging / "audio_demo.json", {"job": {"batches": batches}})
        write_json(staging / "generation_config.json", {
            "dataset": "MIMII public 1.0",
            "dataset_doi": "10.5281/zenodo.3384388",
            "condition": "normal",
            "snr_db": 6,
            "seed": seed,
            "source_channel_number": CHANNEL_NUMBER,
            "sample_rate_hz": SAMPLE_RATE,
            "duration_seconds": DURATION_SECONDS,
            "batches_by_machine": dict(Counter(clip.machine for clip in clips)),
            "sources": sources,
        })
        staging.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory of the MIMII +6 dB ZIPs or extracted folders.")
    parser.add_argument("--batches", type=int, required=True, help="Number of distinct recordings to export.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible sampling seed (default: 42).")
    parser.add_argument("--output", type=Path, help="New dataset directory (default: data_agent-1_MIMIIAudio-<batches>).")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive")

    output_dir = args.output or PACKAGE / f"data_agent-1_MIMIIAudio-{args.batches}"
    try:
        build_dataset(args.source_dir.resolve(), output_dir.resolve(), args.batches, args.seed)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Dataset saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
