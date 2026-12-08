"""Generate paired frequency and temporal attacks on the 50-agent MIMII WAVs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
from importlib import import_module
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import wave

import numpy as np

from .generate_mimii_audio_dataset import FRAME_COUNT, PACKAGE, SAMPLE_RATE, write_json
from .dataset_reference import reference_input
from .mimii_audio_files import AGENTS, load_dataset, read_wave, write_wave


# Reuse the image experiment's source groups, nested masks, and unique clean donors.
image_attacks = import_module("decentralized_truth_discovery.data_agent-50_WeatherPicture-300.generate_pic_attacks")
BAD_RATIOS = (10, 20, 30, 40, 50)
LESS_RELIABLE_SHARE = 0.60
BAND_HZ = (250, 1000)
TRANSITIONS_HZ = (200, 1200)
BAND_GAIN_DB = 5.0
MIN_BAND_SHIFT_DB = 3.0
MAX_REFERENCE_GAP_DB = 6.0
MIN_TREND_GAP_DB = 6.0
FADE_MS = 20
FADE_SAMPLES = SAMPLE_RATE * FADE_MS // 1000
EQ_PADDING = 1024


@dataclass
class AttackDataset:
    ratio: int
    mode: str
    malicious: dict
    donors: dict
    reliability: dict
    batches: list = field(default_factory=list)
    ground_truth: list = field(default_factory=list)
    trend_windows: dict = field(default_factory=dict)

    @property
    def suffix(self) -> str:
        return f"{self.ratio}bad_{self.mode}"


def band_boost() -> np.ndarray:
    frequencies = np.fft.rfftfreq(FRAME_COUNT + 2 * EQ_PADDING, 1 / SAMPLE_RATE)
    rise = np.clip((frequencies - TRANSITIONS_HZ[0]) / (BAND_HZ[0] - TRANSITIONS_HZ[0]), 0, 1)
    fall = np.clip((TRANSITIONS_HZ[1] - frequencies) / (TRANSITIONS_HZ[1] - BAND_HZ[1]), 0, 1)
    raised_cosine = (1 - np.cos(np.pi * rise)) * (1 - np.cos(np.pi * fall)) / 4
    return 10 ** (BAND_GAIN_DB * raised_cosine / 20)


def band_ratio_db(signal: np.ndarray) -> float:
    # The reference bands exclude the EQ transitions. The ratio cancels whole-clip gain.
    freqs = np.fft.rfftfreq(FRAME_COUNT, 1 / SAMPLE_RATE)
    power = abs(np.fft.rfft(np.hanning(FRAME_COUNT) * signal)) ** 2
    inside = (freqs >= BAND_HZ[0]) & (freqs <= BAND_HZ[1])
    outside = ((freqs > 0) & (freqs <= TRANSITIONS_HZ[0])) | (freqs >= TRANSITIONS_HZ[1])
    return float(10 * np.log10((power[inside].sum() + 1e-30) / (power[outside].sum() + 1e-30)))


def numeric_attack(signal: np.ndarray, gain: np.ndarray) -> tuple[np.ndarray, dict]:
    padded = np.pad(signal, EQ_PADDING, mode="reflect")
    filtered = np.fft.irfft(np.fft.rfft(padded) * gain, n=padded.size)[EQ_PADDING:-EQ_PADDING]
    change_db = band_ratio_db(filtered) - band_ratio_db(signal)
    if change_db < MIN_BAND_SHIFT_DB:
        raise ValueError(f"Measured band boost is only {change_db:.3f} dB")
    return filtered, {"band_hz": BAND_HZ, "gain_db": BAND_GAIN_DB, "measured_band_ratio_change_db": change_db}


def window_level_db(signal: np.ndarray, start: int) -> float:
    center = signal[start + FADE_SAMPLES:start + SAMPLE_RATE - FADE_SAMPLES]
    return float(10 * np.log10(np.mean(center**2) + 1e-30))


def choose_windows(reference: np.ndarray, seed: int, index: int) -> tuple[int, int]:
    levels = {second: window_level_db(reference, second * SAMPLE_RATE) for second in range(1, 9)}
    choices = [(first, second) for first in levels for second in range(first + 2, 9)
               if abs(levels[first] - levels[second]) <= MAX_REFERENCE_GAP_DB]
    if not choices:
        raise ValueError(f"Batch {index} has no valid pair of trend windows")
    return random.Random(f"mimii:trend:{seed}:{index}").choice(choices)


def trend_attack(signal: np.ndarray, windows: tuple[int, int], delay_ms: int) -> tuple[np.ndarray, dict]:
    starts = [second * SAMPLE_RATE + delay_ms * SAMPLE_RATE // 1000 for second in windows]
    levels = [window_level_db(signal, start) for start in starts]
    difference = levels[0] - levels[1]
    # If exactly equal, choose an ordering deterministically. Otherwise reflect the donor's ordering.
    target_difference = -float(np.copysign(max(abs(difference), MIN_TREND_GAP_DB), difference))
    first_gain = (target_difference - difference) / 2
    gains = (first_gain, -first_gain)
    modified = signal.copy()
    for start, gain_db in zip(starts, gains):
        envelope_db = np.full(SAMPLE_RATE, gain_db)
        fade = np.linspace(0, gain_db, FADE_SAMPLES, endpoint=False)
        envelope_db[:FADE_SAMPLES] = fade
        envelope_db[-FADE_SAMPLES:] = fade[::-1]
        modified[start:start + SAMPLE_RATE] *= 10 ** (envelope_db / 20)
    after = [window_level_db(modified, start) for start in starts]
    actual_difference = after[0] - after[1]
    if abs(actual_difference - target_difference) > 0.01:
        raise ValueError("Could not obtain the requested window levels")
    return modified, {
        "reference_windows_s": [[second, second + 1] for second in windows],
        "donor_windows_ms": [[second * 1000 + delay_ms, (second + 1) * 1000 + delay_ms] for second in windows],
        "levels_before_db": levels,
        "levels_after_db": after,
        "gain_db_by_window": gains,
        "fade_ms": FADE_MS,
    }


def generate(input_path: Path, output_dir: Path, ratios: list[int], modes: list[str], seed: int,
             batch_limit: int | None, reference_path: Path | None = None) -> None:
    input_path, output_dir = input_path.resolve(), output_dir.resolve()
    data = load_dataset(input_path, AGENTS, batch_limit)
    source_dir = input_path.parent
    config = json.loads((source_dir / "generation_config.json").read_text(encoding="utf-8"))
    originals = {}
    reference_path = reference_input(input_path, reference_path)
    if reference_path is not None:
        reference_data = load_dataset(reference_path, (AGENTS[0],), batch_limit)
        originals = {(batch["batchIndex"], batch["items"][0]["object"]): reference_path.parent / batch["items"][0]["response"]
                     for batch in reference_data["job"]["batches"]}
        tasks = {(batch["batchIndex"], batch["items"][0]["object"]) for batch in data["job"]["batches"]}
        if tasks != originals.keys():
            raise ValueError("The clean candidates and original references must cover the same tasks.")
    datasets = []
    for ratio in ratios:
        count = len(AGENTS) * ratio // 100
        malicious = image_attacks.malicious_agents_by_batch(data, count, seed, less_reliable_error_share=LESS_RELIABLE_SHARE)
        donors = image_attacks.paired_clean_sources(data, malicious, seed)
        reliability = image_attacks.reliability_metadata(list(AGENTS), seed, count, malicious,
                                                         less_reliable_error_share=LESS_RELIABLE_SHARE)
        datasets.extend(AttackDataset(ratio, mode, malicious, donors, reliability) for mode in modes)

    metadata_dir = Path("attack_metadata")
    destinations = []
    for dataset in datasets:
        name = f"audio_demo_{dataset.suffix}.json"
        destinations.extend((Path(f"audios_{dataset.suffix}"), metadata_dir / name, Path(name)))
    for destination in destinations:
        if (output_dir / destination).exists():
            raise ValueError(f"Output already exists: {output_dir / destination}. Choose a new --output-dir.")

    output_dir.mkdir(parents=True, exist_ok=True)
    boost = band_boost()
    with TemporaryDirectory(prefix=".mimii-attacks-", dir=output_dir) as temporary:
        staging = Path(temporary)
        (staging / metadata_dir).mkdir()
        for batch in data["job"]["batches"]:
            index = batch["batchIndex"]
            key = str(index)
            by_agent = {item["agent"]: item for item in batch["items"]}
            object_id = by_agent[AGENTS[0]]["object"]
            records = config["recordings"][key]
            for agent, item in by_agent.items():
                with (source_dir / item["response"]).open("rb") as handle:
                    sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                if records[agent]["response"] != item["response"] or records[agent]["wav_sha256"] != sha256:
                    raise ValueError(f"Honest recording metadata mismatch in batch {key}: {agent}")
            windows = None
            if "trend" in modes:
                original = originals.get((index, object_id), source_dir / by_agent[AGENTS[0]]["response"])
                windows = choose_windows(read_wave(original), seed, index)

            changed = {}
            for dataset in datasets:
                pairs = dataset.donors[key][object_id]
                if dataset.mode == "trend":
                    dataset.trend_windows[key] = [[second, second + 1] for second in windows]
                reports = []
                for item in batch["items"]:
                    agent = item["agent"]
                    source_agent = pairs.get(agent, agent)
                    source_response = by_agent[source_agent]["response"]
                    response = f"audios_{dataset.suffix}/{item['response'].split('/', 1)[1]}"
                    path = staging / response
                    path.parent.mkdir(parents=True, exist_ok=True)
                    parameters = {}
                    sha256 = records[source_agent]["wav_sha256"]
                    if agent in pairs:
                        attack_key = (dataset.mode, source_agent)
                        if attack_key not in changed:
                            signal = read_wave(source_dir / source_response)
                            try:
                                if dataset.mode == "num":
                                    changed[attack_key] = numeric_attack(signal, boost)
                                else:
                                    changed[attack_key] = trend_attack(signal, windows, records[source_agent]["delay_ms"])
                            except ValueError as exc:
                                raise ValueError(f"Batch {index}, {dataset.mode}, donor {source_agent}: {exc}") from exc
                        signal, details = changed[attack_key]
                        parameters = {**details, "output_peak_scale": write_wave(path, signal)}
                        with path.open("rb") as handle:
                            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                    else:
                        shutil.copyfile(source_dir / source_response, path)
                    reports.append({**item, "response": response})
                    dataset.ground_truth.append({
                        "batch_index": index, "object": object_id, "agent": agent, "response": response,
                        "is_polluted": agent in pairs, "source_agent": source_agent, "source_response": source_response,
                        "wav_sha256": sha256, "attack_parameters": parameters,
                    })
                dataset.batches.append({**batch, "items": reports})
            print(f"Attack batch {index}: wrote {len(datasets)} variants of {len(AGENTS)} WAVs", flush=True)

        for dataset in datasets:
            name = f"audio_demo_{dataset.suffix}.json"
            write_json(staging / name, {"job": {**data["job"], "batches": dataset.batches}})
            write_json(staging / metadata_dir / name, {
                "attack_metadata": {
                    "mode": dataset.mode, "seed": seed, "pollution_ratio_percent": dataset.ratio,
                    "clean_input": str(input_path),
                    "selection_rule": "random_reliability_groups", "malicious_agents_by_batch": dataset.malicious,
                    "paired_clean_agents_by_batch": dataset.donors, "trend_windows_by_batch": dataset.trend_windows,
                    **dataset.reliability,
                },
                "audio_ground_truth": dataset.ground_truth,
            })

        (output_dir / metadata_dir).mkdir(exist_ok=True)
        for destination in destinations:
            (staging / destination).rename(output_dir / destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PACKAGE / "data_agent-50_MIMIIAudio-10" / "audio_demo.json")
    parser.add_argument("--reference-input", type=Path, help="Original WAV manifest. Defaults to the dataset's reference manifest.")
    parser.add_argument("--bad-ratios", type=int, nargs="+", choices=BAD_RATIOS, default=BAD_RATIOS)
    parser.add_argument("--modes", nargs="+", choices=("num", "trend"), default=("num", "trend"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--output-dir", type=Path, help="Output directory; default: the input JSON's directory.")
    args = parser.parse_args()
    output = args.output_dir or args.input.parent
    try:
        generate(args.input, output, sorted(set(args.bad_ratios)), list(dict.fromkeys(args.modes)),
                 args.seed, args.limit_batches, args.reference_input)
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"Attack datasets saved to {output.resolve()}")


if __name__ == "__main__":
    main()
