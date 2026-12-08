"""WAV and report helpers shared by the MIMII dataset generators."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import wave

import numpy as np

from .generate_mimii_audio_dataset import FRAME_COUNT, SAMPLE_RATE, SAMPLE_WIDTH


AGENTS = tuple(f"agent-{index}" for index in range(1, 51))


def load_dataset(input_path: Path, agents: tuple[str, ...], limit: int | None = None,
                 *, extract_agent1: bool = False) -> dict:
    data = json.loads(input_path.read_text(encoding="utf-8"))
    batches = sorted(data["job"]["batches"], key=lambda batch: batch["batchIndex"])
    indices = [batch["batchIndex"] for batch in batches]
    if not batches or any(type(index) is not int or index < 1 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("Expected nonempty batches with unique positive integer batchIndex values")
    if limit is not None and not 1 <= limit <= len(batches):
        raise ValueError(f"Expected a batch count between 1 and {len(batches)}, got {limit}")
    batches = batches[:limit]
    responses = set()
    for batch in batches:
        items = batch["items"]
        if extract_agent1:
            items = [item for item in items if item["agent"] == AGENTS[0]]
            batch.update(itemCount=len(items), items=items)
        if (batch["itemCount"] != len(agents) or len(items) != len(agents)
                or {item["agent"] for item in items} != set(agents)
                or len({item["object"] for item in items}) != 1):
            raise ValueError(f"Batch {batch['batchIndex']} must have one object and one report per expected agent")
        for item in items:
            path = PurePosixPath(item["response"])
            if (path.is_absolute() or ".." in path.parts or ":" in item["response"] or "\\" in item["response"]
                    or len(path.parts) != 3 or path.parts[:2] != ("audios", item["agent"]) or path.suffix != ".wav"):
                raise ValueError(f"Invalid audio response path: {item['response']}")
            if path in responses or not (input_path.parent / path).is_file():
                raise ValueError(f"Duplicate or missing audio response: {path}")
            responses.add(path)
    data["job"]["batches"] = batches
    return data


def read_wave(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as source:
        if source.getparams()[:4] != (1, SAMPLE_WIDTH, SAMPLE_RATE, FRAME_COUNT):
            raise ValueError(f"Expected 10-second mono 16 kHz PCM16 WAV: {path}")
        samples = np.frombuffer(source.readframes(FRAME_COUNT), dtype="<i2")
    if samples.size != FRAME_COUNT:
        raise ValueError(f"Truncated WAV: {path}")
    return samples.astype(np.float64) / 32768


def write_wave(path: Path, samples: np.ndarray) -> float:
    if samples.shape != (FRAME_COUNT,) or not np.isfinite(samples).all():
        raise ValueError(f"Invalid mono waveform: {path}")
    peak = float(np.max(np.abs(samples)))
    # Use a single gain for the whole clip if the generated waveform needs headroom.
    scale = min(1.0, (32767 / 32768) / peak) if peak else 1.0
    pcm = np.rint(samples * (32768 * scale)).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as target:
        target.setparams((1, SAMPLE_WIDTH, SAMPLE_RATE, FRAME_COUNT, "NONE", "not compressed"))
        target.writeframes(pcm.tobytes())
    return scale
