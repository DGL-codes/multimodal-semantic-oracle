"""Generate 50-agent chart tasks from each batch's real agent-1 answer."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import sys
import time


PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "decentralized_truth_discovery"
SOURCE = PACKAGE / "data_agent-50_WeatherPicture-300"
sys.path.insert(0, str(SOURCE))
import generate_pic_attacks as attacks


STYLE_CHOICES = {
    "color": ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2", "#be185d", "#374151"],
    "marker": ["o", "s", "^", "D", "v"],
    "line_style": ["-", "--", "-."],
    "line_width": [1.5, 2.0, 2.5, 3.0],
    "marker_size": [5.0, 6.0, 7.0, 8.0],
    "font_family": ["DejaVu Sans", "DejaVu Serif", "DejaVu Sans Mono"],
    "font_size": [9, 10, 11, 12],
    "legend_location": ["upper left", "upper right", "lower left", "lower right"],
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def variant_spec(reference, rng, used_styles):
    spec = copy.deepcopy(reference)
    style = copy.deepcopy(reference["style"])
    while True:
        style.update({key: rng.choice(options) for key, options in STYLE_CHOICES.items()})
        identity = digest(style)
        if identity not in used_styles:
            used_styles.add(identity)
            spec["style"] = style
            return spec


def generate_report(task):
    image = Path(task["image"])
    record_path = Path(task["record_path"])
    record = task["record"]
    if image.is_file() and record_path.is_file():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if (previous.get("input_hash") == record["input_hash"]
                and previous.get("image_sha256") == hashlib.sha256(image.read_bytes()).hexdigest()):
            return task["batch_position"]
    image.parent.mkdir(parents=True, exist_ok=True)
    record_path.parent.mkdir(parents=True, exist_ok=True)
    if task["reference_image"] is not None:
        attacks.copy_clean_image(Path(task["reference_image"]), image)
    else:
        import matplotlib
        matplotlib.use("Agg")
        attacks.render_chart(record["spec"], image)
    record["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    attacks.atomic_json(record_path, record)
    return task["batch_position"]


def build_tasks(data, source, output, batch_count, seed):
    batches = sorted(data["job"]["batches"], key=lambda batch: int(batch["batchIndex"]))
    if len(batches) < batch_count:
        raise ValueError(f"Requested {batch_count} batches, but only {len(batches)} exist")
    batches = copy.deepcopy(batches[:batch_count])
    expected_agents = {f"agent-{number}" for number in range(1, 51)}
    tasks, city_ids = [], set()
    if len({int(batch["batchIndex"]) for batch in batches}) != len(batches):
        raise ValueError("Batch indices must be unique")
    for position, batch in enumerate(batches, 1):
        items = batch["items"]
        if len(items) != 50 or {item["agent"] for item in items} != expected_agents:
            raise ValueError(f"Batch {batch['batchIndex']} must contain agent-1 through agent-50 exactly once")
        reference_item = next(item for item in items if item["agent"] == "agent-1")
        relative = PurePosixPath(reference_item["response"])
        if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 3
                or relative.parts[:2] != ("images", "agent-1") or relative.suffix != ".png"):
            raise ValueError(f"Unexpected agent-1 image path: {relative}")
        source_image = source / Path(*relative.parts)
        source_record = source / "agent_responses/agent-1" / Path(relative.name).with_suffix(".json")
        reference_record = json.loads(source_record.read_text(encoding="utf-8"))
        reference_spec = reference_record["spec"]
        attacks.validate_spec(reference_spec, source_record)
        source_bytes = source_image.read_bytes()
        if source_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid reference PNG: {source_image}")
        image_hash = hashlib.sha256(source_bytes).hexdigest()
        rng = random.Random(digest({"seed": seed, "batch_index": batch["batchIndex"]}))
        used_styles = {digest(reference_spec["style"])}
        for item in sorted(items, key=lambda item: int(item["agent"][6:])):
            if item["object"] != reference_item["object"]:
                raise ValueError("All agents in a batch must answer the same object")
            agent = item["agent"]
            spec = copy.deepcopy(reference_spec) if agent == "agent-1" else variant_spec(reference_spec, rng, used_styles)
            provenance = {
                "generator": "agent1_style_variants_v1", "seed": seed,
                "reference_dataset": source.name, "reference_response": relative.as_posix(),
                "reference_image_sha256": image_hash, "batch_index": batch["batchIndex"],
                "agent": agent, "synthetic_style_variant": agent != "agent-1",
            }
            record = copy.deepcopy(reference_record) if agent == "agent-1" else {"spec": spec}
            record.update(provenance=provenance, input_hash=digest({"spec": spec, "provenance": provenance}))
            image_relative = Path("images") / agent / relative.name
            item["response"] = image_relative.as_posix()
            tasks.append({
                "batch_position": position, "image": str(output / image_relative),
                "record_path": str(output / "agent_responses" / agent / Path(relative.name).with_suffix(".json")),
                "record": record, "reference_image": str(source_image) if agent == "agent-1" else None,
            })
        batch["itemCount"] = len(items)
        city_ids.add(relative.name.split("_")[0])
    result = copy.deepcopy(data)
    result["job"]["batches"] = batches
    return result, tasks, city_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE / "pic_demo.json")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "data_agent-50_WeatherPicture-50")
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.batches <= 0 or args.workers <= 0:
        parser.error("--batches and --workers must be positive")
    input_path, output = args.input.resolve(), args.output_dir.resolve()
    source = input_path.parent
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Source and output datasets must be separate directories")
    data = json.loads(input_path.read_text(encoding="utf-8"))
    result, tasks, city_ids = build_tasks(data, source, output, args.batches, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for completed, batch_position in enumerate(pool.map(generate_report, tasks, chunksize=5), 1):
            if completed % 50 == 0:
                elapsed = time.monotonic() - started
                eta = elapsed / completed * (len(tasks) - completed)
                print(f"Batch {batch_position}/{args.batches}; images {completed}/{len(tasks)}; "
                      f"elapsed {elapsed:.1f}s; ETA {eta:.1f}s", flush=True)
    config_path = source / "generation_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    config.update(generator_version=3, generator="agent1_style_variants_v1", agents=50,
                  batches=args.batches, source_dataset=source.name, reference_agent="agent-1",
                  synthetic_reports=49 * args.batches, seed=args.seed, style_choices=STYLE_CHOICES)
    if "cities" in config:
        config["cities"] = [city for city in config["cities"] if city["id"] in city_ids]
    for city_id in sorted(city_ids):
        weather = source / "weather_sources" / f"{city_id}.json"
        if weather.is_file():
            destination = output / "weather_sources" / weather.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            attacks.copy_clean_image(weather, destination)
    attacks.atomic_json(output / "generation_config.json", config)
    attacks.atomic_json(output / "attack_naming.json", {"bad_unit": "percent", "agent_count": 50})
    attacks.atomic_json(output / "pic_demo.json", result)
    print(f"Completed {args.batches} batches, {len(tasks)} images. Dataset: {output / 'pic_demo.json'}", flush=True)


if __name__ == "__main__":
    main()
