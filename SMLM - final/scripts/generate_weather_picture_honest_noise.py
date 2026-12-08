"""Create clean weather charts with bounded source bias and daily noise."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import sys
from tempfile import TemporaryDirectory


PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "decentralized_truth_discovery"
sys.path.insert(0, str(PACKAGE / "data_agent-50_WeatherPicture-300"))
import generate_pic_attacks as attacks
from decentralized_truth_discovery.examples.dataset_reference import reference_input
from scripts.generate_weather_picture_variants import STYLE_CHOICES, digest, variant_spec


AGENTS = tuple(f"agent-{i}" for i in range(1, 51))


def fixed_biases(agents, seed):
    rng = random.Random(f"honest-bias-{seed}")
    varying = sorted(set(agents), key=lambda agent: int(agent[6:]))
    signs = [1] * (len(varying) // 2) + [-1] * (len(varying) - len(varying) // 2)
    rng.shuffle(signs)
    return {agent: sign * rng.uniform(0.0, 0.1) for agent, sign in zip(varying, signs)}


def noisy_values(values, bias, rng):
    # Resample daily noise if rounding would leave every displayed value unchanged.
    while True:
        daily = [rng.uniform(-0.1, 0.1) for _ in values]
        result = [round(value + bias + noise, 1) for value, noise in zip(values, daily)]
        if result != values:
            return result, daily


def generate(source, output, seed=42, batch_count=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Source and output datasets must be separate directories")
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}. Choose a new --output-dir.")
    clean_input = source / "pic_demo.json"
    separate = reference_input(clean_input)
    original_input = separate or clean_input
    data, originals, agents = attacks.load_inputs(original_input, batch_count, extract_agent1=separate is None)
    batches = data["job"]["batches"]
    if batch_count is not None and len(batches) != batch_count:
        raise ValueError(f"Requested {batch_count} batches, but only {len(batches)} exist.")
    if agents != ["agent-1"]:
        raise ValueError(f"Expected a reference manifest containing only original agent-1 reports: {original_input}")
    biases = fixed_biases(AGENTS, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".weather-honest-", dir=output.parent) as temporary:
        staging = Path(temporary) / output.name
        write_dataset(source, staging, data, originals, biases, original_input.parent, seed)
        staging.rename(output)
    print(f"Completed clean dataset: {output}", flush=True)


def write_dataset(source, output, data, originals, biases, reference_root, seed):
    import matplotlib
    matplotlib.use("Agg")
    batches = data["job"]["batches"]
    candidate_batches = [{**batch, "itemCount": 0, "items": []} for batch in batches]
    for position, original in enumerate(originals, 1):
        batch_index, obj = attacks.task_key(data, original)
        relative = original.relative_image
        ref_item = batches[original.batch_position]["items"][original.item_position]
        candidate_batch = candidate_batches[original.batch_position]
        for path in (Path("images") / relative, Path("agent_responses") / relative.with_suffix(".json")):
            target = output / "reference" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            attacks.copy_clean_image(reference_root / path, target)
        style_rng = random.Random(digest({"seed": seed, "batch_index": batch_index, "object": obj}))
        used_styles = {digest(original.spec["style"])}
        base_values = original.spec["temperatures_c"]
        for agent, bias in biases.items():
            variant = Path(agent) / relative.name
            response = (Path("images") / variant).as_posix()
            image = output / response
            record_path = output / "agent_responses" / variant.with_suffix(".json")
            image.parent.mkdir(parents=True, exist_ok=True)
            record_path.parent.mkdir(parents=True, exist_ok=True)
            spec = variant_spec(original.spec, style_rng, used_styles)
            rng = random.Random(f"honest-daily-{seed}-{agent}-{batch_index}-{relative.name}")
            values, daily = noisy_values(base_values, bias, rng)
            spec["temperatures_c"] = values
            noise = {
                "seed": seed, "source_dataset": source.name,
                "reference_response": PurePosixPath("reference/images", *relative.parts).as_posix(),
                "fixed_bias_c": bias, "daily_noise_c": daily,
                "original_temperatures_c": base_values,
                "displayed_deltas_c": [round(new - old, 1) for new, old in zip(values, base_values)],
            }
            attacks.render_chart(spec, image)
            attacks.atomic_json(record_path, {
                "spec": spec, "honest_noise": noise, "input_hash": digest({"spec": spec, "honest_noise": noise}),
                "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
            })
            candidate_batch["items"].append({**ref_item, "agent": agent, "response": response})
        candidate_batch["itemCount"] = len(candidate_batch["items"])
        print(f"Clean batch {original.batch_position + 1}/{len(batches)}; "
              f"images {position * len(biases)}/{len(originals) * len(biases)}", flush=True)
    weather = source / "weather_sources"
    for path in sorted(weather.glob("*.json")):
        target = output / "weather_sources" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        attacks.copy_clean_image(path, target)
    config_path = source / "generation_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    settings = {
        "seed": seed, "fixed_bias_bound_c": 0.1, "daily_noise_bound_c": 0.1,
        "fixed_bias_c": biases, "reference_agent": "agent-1", "rounding_decimals": 1,
        "reference_input": "reference/pic_demo.json",
        "daily_noise": "independent uniform draws; resample an all-unchanged rounded report",
    }
    config.update(generator="honest_weather_variants_v2", source_dataset=source.name,
                  reference_input=settings["reference_input"], style_choices=STYLE_CHOICES,
                  synthetic_reports=len(originals) * len(biases), batches=len(batches),
                  agents=len(biases), honest_noise=settings)
    attacks.atomic_json(output / "honest_noise.json", settings)
    attacks.atomic_json(output / "generation_config.json", config)
    attacks.atomic_json(output / "attack_naming.json", {"bad_unit": "percent", "agent_count": len(biases)})
    attacks.atomic_json(output / settings["reference_input"], data)
    attacks.atomic_json(output / "pic_demo.json", {**data, "job": {**data["job"], "batches": candidate_batches}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=PACKAGE / "data_agent-50_WeatherPicture-10Copy",
                        help="Existing dataset containing the original agent-1 chart and generation record.")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "data_agent-50_WeatherPicture-10_Symmetric")
    parser.add_argument("--batches", type=int, help="Number of source batches to use; default: all.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batches is not None and args.batches < 1:
        parser.error("--batches must be positive.")
    generate(args.source_dir, args.output_dir, args.seed, args.batches)


if __name__ == "__main__":
    main()
