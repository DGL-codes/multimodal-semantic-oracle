"""Generate 50 honest audio reports per MIMII reference batch."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import random
import shutil
from tempfile import TemporaryDirectory
import wave

import numpy as np

from decentralized_truth_discovery.examples.dataset_reference import reference_input
from decentralized_truth_discovery.examples.generate_mimii_audio_dataset import (
    FRAME_COUNT, PACKAGE, SAMPLE_RATE, write_json,
)
from decentralized_truth_discovery.examples.mimii_audio_files import AGENTS, load_dataset, read_wave, write_wave


GAIN_RANGE_DB = (-1.5, 1.5)
SNR_RANGE_DB = (30.0, 35.0)
DELAYS_MS = (-20, -10, 0, 10, 20)


def honest_wave(padded: np.ndarray, padding: int, gain_db: float, delay_ms: int,
                snr_db: float, noise_seed: int) -> np.ndarray:
    start = padding - delay_ms * SAMPLE_RATE // 1000
    signal = padded[start:start + FRAME_COUNT] * 10 ** (gain_db / 20)
    frequencies = np.fft.rfft(np.random.default_rng(noise_seed).standard_normal(FRAME_COUNT))
    frequencies[0] = 0
    frequencies[1:] /= np.sqrt(np.arange(1, frequencies.size))
    noise = np.fft.irfft(frequencies, n=FRAME_COUNT)
    noise_scale = np.sqrt(np.sum(signal**2) / np.sum(noise**2)) * 10 ** (-snr_db / 20)
    return signal + noise_scale * noise


def generate(source_dir: Path, output_dir: Path | None, batch_count: int | None, seed: int) -> Path:
    source_dir = source_dir.resolve()
    source_input = source_dir / "audio_demo.json"
    original_input = reference_input(source_input)
    data = load_dataset(original_input or source_input, (AGENTS[0],), batch_count,
                        extract_agent1=original_input is None)
    batches = data["job"]["batches"]
    output_dir = (output_dir or PACKAGE / f"data_agent-50_MIMIIAudio-{len(batches)}_Symmetric").resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}. Choose a new --output-dir.")
    gains = {agent: random.Random(f"mimii:honest:{seed}:gain:{agent}").uniform(*GAIN_RANGE_DB)
             for agent in AGENTS}
    padding = max(DELAYS_MS) * SAMPLE_RATE // 1000
    recordings = {}
    reference_batches = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mimii-honest-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / output_dir.name
        for batch in batches:
            index = batch["batchIndex"]
            reference = batch["items"][0]
            source = (original_input or source_input).parent / reference["response"]
            base = read_wave(source)
            if not np.any(base):
                raise ValueError(f"Silent reference WAV: {source}")
            padded = np.pad(base, (padding, padding), mode="reflect")
            reference_file = staging / "reference" / reference["response"]
            reference_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, reference_file)
            reference_batches.append({**batch, "itemCount": 1, "items": [reference]})
            reports = []
            batch_records = {}
            for agent in AGENTS:
                response = PurePosixPath("audios", agent, source.name).as_posix()
                target = staging / response
                gain_db = gains[agent]
                rng = random.Random(f"mimii:honest:{seed}:{index}:{agent}")
                delay_ms = rng.choice(DELAYS_MS)
                snr_db = rng.uniform(*SNR_RANGE_DB)
                noise_seed = rng.getrandbits(64)
                signal = honest_wave(padded, padding, gain_db, delay_ms, snr_db, noise_seed)
                peak_scale = write_wave(target, signal)
                reports.append({**reference, "agent": agent, "response": response})
                with target.open("rb") as handle:
                    sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                batch_records[agent] = {
                    "response": response, "gain_db": gain_db, "delay_ms": delay_ms,
                    "added_noise_snr_db": snr_db, "noise_seed": noise_seed,
                    "output_peak_scale": peak_scale, "wav_sha256": sha256,
                }
            recordings[str(index)] = batch_records
            batch.update(itemCount=len(reports), items=reports)
            print(f"Honest batch {index}: wrote {len(reports)} WAVs", flush=True)

        write_json(staging / "audio_demo.json", data)
        write_json(staging / "reference/audio_demo.json", {"job": {**data["job"], "batches": reference_batches}})
        write_json(staging / "generation_config.json", {
            "generator": "mimii_audio_honest_variants",
            "reference_dataset": str(original_input or source_input),
            "reference_input": "reference/audio_demo.json",
            "reference_agent": AGENTS[0],
            "seed": seed,
            "agents": len(AGENTS),
            "batches": len(batches),
            "gain_range_db": GAIN_RANGE_DB,
            "added_noise_snr_range_db": SNR_RANGE_DB,
            "delay_choices_ms": DELAYS_MS,
            "delay_padding": "reflect",
            "fixed_gain_db_by_agent": gains,
            "recordings": recordings,
        })
        staging.rename(output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PACKAGE / "data_agent-1_MIMIIAudio-10",
                        help="Original one-agent dataset or an existing dataset with an original agent-1 reference.")
    parser.add_argument("--batches", type=int, help="Number of reference batches to use; default: all.")
    parser.add_argument("--output-dir", type=Path, help="New dataset directory; default: data_agent-50_MIMIIAudio-<batches>_Symmetric.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        output = generate(args.source_dir, args.output_dir, args.batches, args.seed)
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Dataset saved to {output}")


if __name__ == "__main__":
    main()
