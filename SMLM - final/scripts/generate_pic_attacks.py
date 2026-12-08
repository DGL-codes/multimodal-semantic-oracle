#!/usr/bin/env python3
"""Build reproducible weather-chart attacks from pic_demo.json.

Run this file next to pic_demo.json, images/, and agent_responses/.
The only third-party dependency is matplotlib. No API or model is used.
Default malicious ratios are 10%, 20%, 30%, 40%, and 50% in two modes:
num (a uniform +5 C shift) and trend (range-midpoint reflection).
Every malicious numeric report shifts each temperature upward by 5 C.
By default, two equally sized reliability groups are sampled once. Each batch
resamples malicious sources, with 75% of error slots allocated in expectation
to the less reliable group and 25% to the more reliable group. The total error
count is exact. This mode supports malicious ratios up to 50%.
Use --selection-mode prefix for the first k% of sources by numeric agent ID.
Use --selection-mode source-fixed for randomly sampled, persistent sources.
Use --selection-mode per-batch for independently shuffled sources per batch.
Use --paired-perturbations to pair each poisoned chart with a distinct clean chart in its task.
All selection modes share their source ordering across attack modes and ratios.
For 50 agents these correspond to 5, 10, 15, 20, and 25 malicious agents.
Each output has its own complete images_<count>bad_<mode>/ directory.
Use --limit-batches 1 --output-dir preview_batch1 for a small local preview.
Re-running regenerates the requested outputs. Files are replaced atomically,
and each dataset JSON is published after all of its images are complete.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import sys
import tempfile
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from decentralized_truth_discovery.examples.dataset_reference import reference_input

SELECTION_RULES = {
    "reliability-groups": "random_reliability_groups",
    "prefix": "first_k_agents",
    "source-fixed": "random_source_fixed",
    "per-batch": "random_per_batch",
}
LESS_RELIABLE_ERROR_SHARE = 0.75
SUPPORTED_RELIABILITY_ERROR_SHARES = (0.60, 0.70, LESS_RELIABLE_ERROR_SHARE)


@dataclass
class Report:
    batch_position: int
    item_position: int
    agent: str
    relative_image: Path
    spec: dict


def atomic_json(path: Path, payload) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_spec(spec: dict, config_path: Path) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"Missing chart spec in {config_path}")
    dates = spec.get("dates")
    values = spec.get("temperatures_c")
    if not isinstance(dates, list) or not isinstance(values, list) or len(dates) < 2 or len(dates) != len(values):
        raise ValueError(f"Chart requires matching dates and temperatures: {config_path}")
    parsed_dates = [date.fromisoformat(day) for day in dates]
    if parsed_dates != sorted(set(parsed_dates)):
        raise ValueError(f"Chart dates must increase strictly: {config_path}")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise ValueError(f"Chart temperatures must be finite numbers: {config_path}")
    if not isinstance(spec.get("title"), str) or not spec["title"].strip():
        raise ValueError(f"Chart requires a title: {config_path}")
    style = spec.get("style")
    required = {"color", "line_style", "marker", "width", "height"}
    if not isinstance(style, dict) or not required.issubset(style):
        raise ValueError(f"Incomplete chart style: {config_path}")
    for dimension in ("width", "height"):
        value = style[dimension]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Invalid chart {dimension}: {config_path}")


def load_inputs(input_path: Path, limit_batches: int | None = None, *,
                extract_agent1: bool = False) -> tuple[dict, list[Report], list[str]]:
    root = input_path.parent
    data = json.loads(input_path.read_text(encoding="utf-8"))
    batches = data["job"]["batches"]
    if not isinstance(batches, list) or not batches:
        raise ValueError("The input dataset must contain batches.")
    if limit_batches is not None:
        batches = batches[:limit_batches]
        data["job"]["batches"] = batches
    reports = []
    agents = set()
    seen_images = set()
    seen_reports = set()
    task_dates = {}
    batch_indices = set()
    for batch_position, batch in enumerate(batches):
        batch_index = batch["batchIndex"]
        if batch_index in batch_indices:
            raise ValueError(f"Duplicate batchIndex: {batch_index}")
        batch_indices.add(batch_index)
        if extract_agent1:
            items = [item for item in batch["items"] if item["agent"] == "agent-1"]
            if not items or {item["object"] for item in items} != {item["object"] for item in batch["items"]}:
                raise ValueError(f"Missing original agent-1 reference in batch {batch_index}")
            batch.update(itemCount=len(items), items=items)
        for item_position, item in enumerate(batch["items"]):
            agent = item["agent"]
            if not isinstance(agent, str) or not agent.startswith("agent-") or not agent[6:].isdigit():
                raise ValueError(f"Invalid agent name: {agent!r}")
            key = (batch_index, item["object"], agent)
            if key in seen_reports:
                raise ValueError(f"Duplicate source/task report: {key}")
            seen_reports.add(key)
            relative = PurePosixPath(item["response"])
            if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 3 or relative.parts[:2] != ("images", agent):
                raise ValueError(f"Expected images/{agent}/<file>.png: {item['response']!r}")
            relative_image = Path(*relative.parts[1:])
            if relative_image.suffix.lower() != ".png" or relative_image in seen_images:
                raise ValueError(f"Invalid or reused image path: {relative_image}")
            seen_images.add(relative_image)
            image_path = root / "images" / relative_image
            config_path = root / "agent_responses" / relative_image.with_suffix(".json")
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing clean image: {image_path}")
            with image_path.open("rb") as handle:
                if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise ValueError(f"Invalid clean PNG signature: {image_path}")
            if not config_path.is_file():
                raise FileNotFoundError(f"Missing saved chart config: {config_path}")
            spec = json.loads(config_path.read_text(encoding="utf-8")).get("spec")
            validate_spec(spec, config_path)
            task = (batch_index, item["object"])
            dates = tuple(spec["dates"])
            if task in task_dates and task_dates[task] != dates:
                raise ValueError(f"Clean agents disagree on the chart dates: {task}")
            task_dates[task] = dates
            reports.append(Report(batch_position, item_position, agent, relative_image, spec))
            agents.add(agent)
        if (batch_position + 1) % 50 == 0:
            print(f"Validated {batch_position + 1}/{len(batches)} batches", flush=True)
    agent_names = sorted(agents, key=lambda agent: int(agent[6:]))
    expected = [f"agent-{number}" for number in range(1, len(agent_names) + 1)]
    if agent_names != expected:
        raise ValueError("Expected consecutive agent IDs starting with agent-1.")
    if not reports:
        raise ValueError("The input dataset contains no image reports.")
    return data, reports, agent_names


def numeric_offsets(agents: list[str], seed: int = 42) -> dict[str, float]:
    """Every source uses +5 C. Accept seed for existing callers."""
    return {agent: 5.0 for agent in sorted(agents, key=lambda agent: int(agent[6:]))}


def source_reliability_groups(agents: list[str], seed: int) -> dict[str, list[str]]:
    agents = sorted(agents, key=lambda agent: int(agent[6:]))
    if len(agents) < 2 or len(agents) % 2:
        raise ValueError("Reliability groups require an even number of sources, at least two")
    random.Random(f"weather-attacks:{seed}:reliability-groups:sources").shuffle(agents)
    midpoint = len(agents) // 2
    return {"less_reliable": agents[:midpoint], "more_reliable": agents[midpoint:]}


def malicious_agents_by_batch(
    data: dict, bad_count: int, seed: int = 42, selection_mode: str = "reliability-groups",
    *, less_reliable_error_share: float = LESS_RELIABLE_ERROR_SHARE,
) -> dict[str, list[str]]:
    if selection_mode not in SELECTION_RULES:
        raise ValueError(f"Unknown source selection mode: {selection_mode}")
    batches = data["job"]["batches"]
    groups = None
    if selection_mode in {"prefix", "source-fixed", "reliability-groups"} and batches:
        sources = {item["agent"] for item in batches[0]["items"]}
        if any({item["agent"] for item in batch["items"]} != sources for batch in batches):
            raise ValueError("Fixed-source selection requires the same source set in every batch")
        if selection_mode == "reliability-groups":
            groups = source_reliability_groups(list(sources), seed)
            if not 0 <= bad_count <= len(sources) // 2:
                raise ValueError("Reliability-group selection supports malicious ratios from 0% to 50%")
            if less_reliable_error_share not in SUPPORTED_RELIABILITY_ERROR_SHARES:
                raise ValueError("Reliability groups require a 60/40, 70/30, or 75/25 error allocation")
            share_percent = round(100 * less_reliable_error_share)
            quota, remainder = divmod(share_percent * bad_count, 100)
    selected = {}
    for batch in batches:
        agents = sorted({item["agent"] for item in batch["items"]}, key=lambda agent: int(agent[6:]))
        if not 0 <= bad_count <= len(agents):
            raise ValueError(f"Invalid malicious count for batch {batch['batchIndex']}: {bad_count}")
        if selection_mode == "reliability-groups":
            rng = random.Random(f"weather-attacks:{seed}:reliability-groups:batch:{batch['batchIndex']}")
            # Sharing this draw and both permutations across ratios makes masks nested.
            less_count = quota + (rng.random() >= (100 - remainder) / 100)
            less, more = groups["less_reliable"].copy(), groups["more_reliable"].copy()
            rng.shuffle(less)
            rng.shuffle(more)
            agents = less[:less_count] + more[:bad_count - less_count]
        elif selection_mode != "prefix":
            shuffle_seed = f"weather-attacks:{seed}:source-fixed"
            if selection_mode == "per-batch":
                shuffle_seed = f"weather-attacks:{seed}:batch:{batch['batchIndex']}"
            random.Random(shuffle_seed).shuffle(agents)
        selected[str(batch["batchIndex"])] = sorted(agents[:bad_count], key=lambda agent: int(agent[6:]))
    return selected


def reliability_metadata(
    agents: list[str], seed: int, bad_count: int, by_batch: dict,
    *, less_reliable_error_share: float = LESS_RELIABLE_ERROR_SHARE,
) -> dict:
    groups = source_reliability_groups(agents, seed)
    counts = Counter(agent for selected in by_batch.values() for agent in selected)
    total = len(by_batch)
    statistics = {}
    for group, sources in groups.items():
        share = less_reliable_error_share if group == "less_reliable" else 1 - less_reliable_error_share
        for agent in sources:
            statistics[agent] = {
                "group": group, "total_batches": total, "corrupted_batches": counts[agent],
                "correct_batches": total - counts[agent], "correct_rate": (total - counts[agent]) / total,
                "expected_correct_rate": 1 - share * bad_count / len(sources),
            }
    return {"source_groups": groups, "less_reliable_error_share": less_reliable_error_share,
            "per_source_statistics": statistics}


def paired_clean_sources(data: dict, by_batch: dict, seed: int) -> dict:
    pairs = {}
    for batch in data["job"]["batches"]:
        index = str(batch["batchIndex"])
        bad = set(by_batch[index])
        objects = {}
        for item in batch["items"]:
            objects.setdefault(str(item["object"]), set()).add(item["agent"])
        pairs[index] = {}
        for object_id, sources in objects.items():
            clean = sorted(sources - bad)
            if not bad.issubset(sources) or len(bad) > len(clean):
                raise ValueError(f"Paired perturbations need a distinct clean source per polluted source: {index}, {object_id}")
            rng = random.Random(f"weather-attacks:{seed}:pairing:{index}:{object_id}")
            pairs[index][object_id] = dict(zip(sorted(bad), rng.sample(clean, len(bad))))
    return pairs


def attacked_spec(spec: dict, mode: str, numeric_offset: float = 5.0, *,
                  base_values: list | None = None, mirror_sum: Decimal | None = None) -> dict:
    result = copy.deepcopy(spec)
    values = spec["temperatures_c"] if base_values is None else [Decimal(str(value)) for value in base_values]
    if mode == "num":
        if numeric_offset not in {-5.0, 5.0}:
            raise ValueError("Numeric offset must be +5 or -5 Celsius")
        offset = numeric_offset if base_values is None else Decimal(str(numeric_offset))
        shifted = [value + offset for value in values]
    elif mode == "trend":
        if mirror_sum is None:
            mirror_sum = min(values) + max(values)
        shifted = [mirror_sum - value for value in values]
    else:
        raise ValueError(f"Unknown attack mode: {mode}")
    result["temperatures_c"] = [round(value, 1) for value in shifted] if base_values is None else list(map(float, shifted))
    return result


def task_key(data, report):
    batch = data["job"]["batches"][report.batch_position]
    item = batch["items"][report.item_position]
    return int(batch["batchIndex"]), str(item["object"])


def load_reference_reports(path: Path, limit_batches: int | None = None):
    data, reports, agents = load_inputs(path, limit_batches)
    references = {task_key(data, report): report for report in reports}
    if agents != ["agent-1"] or len(references) != len(reports):
        raise ValueError(f"Expected one original agent-1 reference per task: {path}")
    return references


def validate_generation_plan(data: dict, reports: list[Report], by_batch: dict,
                             mode: str, offsets: dict, paired_sources: dict | None = None,
                             reference_specs: dict | None = None) -> dict:
    references = reference_specs if reference_specs is not None else {
        task_key(data, report): report.spec for report in reports if report.agent == "agent-1"
    }
    clean_specs = {}
    attacked = {}
    for report in reports:
        item = data["job"]["batches"][report.batch_position]["items"][report.item_position]
        if paired_sources is not None:
            clean_specs[(report.batch_position, str(item["object"]), report.agent)] = report.spec
    for report in reports:
        batch = data["job"]["batches"][report.batch_position]
        item = batch["items"][report.item_position]
        reference = references.get(task_key(data, report))
        if reference is None or report.spec["dates"] != reference["dates"]:
            raise ValueError("Every task requires a clean agent-1 reference with matching dates")
        differences = [abs(Decimal(str(value)) - Decimal(str(expected)))
                       for value, expected in zip(report.spec["temperatures_c"], reference["temperatures_c"])]
        if any(error > Decimal("0.2") for error in differences):
            raise ValueError(f"Clean image exceeds the 0.2 C reference tolerance: {report.relative_image}")
        if report.agent in by_batch[str(batch["batchIndex"])]:
            base_values, mirror_sum = None, None
            if paired_sources is not None:
                object_id = str(item["object"])
                donor = paired_sources[str(batch["batchIndex"])][object_id][report.agent]
                base_values = clean_specs[(report.batch_position, object_id, donor)]["temperatures_c"]
                if mode == "trend":
                    anchor = [Decimal(str(value)) for value in reference["temperatures_c"]]
                    mirror_sum = min(anchor) + max(anchor)
            spec = attacked_spec(report.spec, mode, offsets.get(report.agent, 5.0),
                                 base_values=base_values, mirror_sum=mirror_sum)
            differences = [abs(Decimal(str(value)) - Decimal(str(expected)))
                           for value, expected in zip(spec["temperatures_c"], reference["temperatures_c"])]
            if all(error <= Decimal("0.2") for error in differences):
                raise ValueError(f"Polluted image still passes the 0.2 C reference tolerance: {report.relative_image}")
            attacked[(report.batch_position, report.item_position)] = spec
    return attacked


def render_chart(spec: dict, path: Path) -> None:
    # Optional style fields are also used by the agent-1 style-variant dataset.
    import matplotlib.pyplot as plt

    style = spec["style"]
    values = spec["temperatures_c"]
    temporary = None
    font_settings = {}
    if "font_family" in style:
        font_settings["font.family"] = style["font_family"]
    if "font_size" in style:
        font_settings["font.size"] = style["font_size"]
    with plt.rc_context(font_settings):
        figure, axis = plt.subplots(figsize=(style["width"] / 100, style["height"] / 100), dpi=100)
        try:
            positions = list(range(len(values)))
            axis.plot(positions, values, color=style["color"], linestyle=style["line_style"],
                      marker=style["marker"], linewidth=style.get("line_width", 2),
                      markersize=style.get("marker_size", plt.rcParams["lines.markersize"]),
                      label="Daily mean temperature")
            axis.set_xticks(positions, spec["dates"], rotation=35, ha="right")
            axis.set_title(spec["title"])
            axis.set_xlabel("Date (Asia/Shanghai)")
            axis.set_ylabel("Daily mean temperature (C)")
            padding = max(1, (max(values) - min(values)) * 0.15)
            axis.set_ylim(min(values) - padding, max(values) + padding)
            axis.grid(alpha=0.25)
            for position, value in zip(positions, values):
                axis.annotate(f"{value:g}", (position, value), xytext=(0, 7), textcoords="offset points", ha="center")
            if "legend_location" in style:
                anchors = {"upper left": (1.01, 1), "lower left": (1.01, 0),
                           "upper right": (-0.01, 1), "lower right": (-0.01, 0)}
                location = style["legend_location"]
                axis.legend(loc=location, bbox_to_anchor=anchors[location])
            figure.tight_layout()
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as handle:
                temporary = Path(handle.name)
            figure.savefig(temporary, format="png")
            os.replace(temporary, path)
        finally:
            plt.close(figure)
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def copy_clean_image(source: Path, destination: Path) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as handle:
            temporary = Path(handle.name)
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def generate_dataset(
    data: dict, reports: list[Report], input_path: Path, bad_count: int,
    mode: str, output_dir: Path | None = None, seed: int = 42,
    selection_mode: str = "reliability-groups",
    *, less_reliable_error_share: float = LESS_RELIABLE_ERROR_SHARE, paired_perturbations: bool = False,
    reference_specs: dict | None = None,
) -> None:
    source_root = input_path.parent
    root = output_dir if output_dir is not None else source_root
    root.mkdir(parents=True, exist_ok=True)
    naming = root / "attack_naming.json"
    percent_names = naming.is_file() and json.loads(naming.read_text(encoding="utf-8")).get("bad_unit") == "percent"
    agent_count = len({report.agent for report in reports})
    name_number = bad_count * 100 // agent_count if percent_names else bad_count
    image_folder = f"images_{name_number}bad_{mode}"
    output_path = root / f"{input_path.stem}_{name_number}bad_{mode}.json"
    batch_agents = malicious_agents_by_batch(
        data, bad_count, seed, selection_mode, less_reliable_error_share=less_reliable_error_share,
    )
    malicious_agents = {agent for selected in batch_agents.values() for agent in selected}
    offsets = numeric_offsets(list({report.agent for report in reports}), seed) if mode == "num" else {}
    paired_sources = paired_clean_sources(data, batch_agents, seed) if paired_perturbations else None
    attack_specs = None
    if selection_mode == "reliability-groups" or paired_perturbations or reference_specs is not None:
        attack_specs = validate_generation_plan(data, reports, batch_agents, mode, offsets, paired_sources, reference_specs)
    output = copy.deepcopy(data)
    output["attack_metadata"] = {
        "mode": mode, "seed": seed,
        "selection_rule": SELECTION_RULES[selection_mode],
        "malicious_agents_by_batch": batch_agents,
        "numeric_offsets_c": {agent: offsets[agent] for agent in offsets if agent in malicious_agents},
    }
    if selection_mode == "reliability-groups":
        output["attack_metadata"].update(reliability_metadata(
            list({report.agent for report in reports}), seed, bad_count, batch_agents,
            less_reliable_error_share=less_reliable_error_share,
        ))
    if paired_sources is not None:
        output["attack_metadata"]["paired_clean_agents_by_batch"] = paired_sources
    output["image_ground_truth"] = []
    started = time.monotonic()
    corrupted = 0
    print(f"\nStarting {output_path.name}; source selection={selection_mode}; "
          f"{bad_count} malicious agents per batch; seed={seed}", flush=True)
    for position, report in enumerate(reports, 1):
        destination = root / image_folder / report.relative_image
        destination.parent.mkdir(parents=True, exist_ok=True)
        batch_index = data["job"]["batches"][report.batch_position]["batchIndex"]
        spec = report.spec
        if report.agent in batch_agents[str(batch_index)]:
            spec = (attacked_spec(report.spec, mode, offsets.get(report.agent, 5.0)) if attack_specs is None
                    else attack_specs[(report.batch_position, report.item_position)])
            render_chart(spec, destination)
            corrupted += 1
        else:
            copy_clean_image(source_root / "images" / report.relative_image, destination)
        item = output["job"]["batches"][report.batch_position]["items"][report.item_position]
        item["response"] = (Path(image_folder) / report.relative_image).as_posix()
        output["image_ground_truth"].append({
            "batch_index": batch_index, "object": item["object"], "agent": report.agent,
            "image": item["response"], "image_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "facts": {"dates": spec["dates"], "temperatures_c": spec["temperatures_c"], "unit": "C"},
        })
        if position % 500 == 0 or position == len(reports):
            print(
                f"  {position}/{len(reports)} images; malicious={corrupted}; "
                f"elapsed={time.monotonic() - started:.1f}s", flush=True,
            )
    atomic_json(output_path, output)
    print(f"Completed {output_path.name}; images={len(reports)}; malicious={corrupted}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().with_name("pic_demo.json"))
    parser.add_argument("--reference-input", type=Path, help="Original chart manifest. Defaults to the dataset's reference manifest.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--bad-ratios", type=int, nargs="+", help="Malicious percentages; default: 10 20 30 40 50.")
    selection.add_argument("--bad-counts", type=int, nargs="+", help="Explicit malicious agent counts, as an alternative to percentages.")
    parser.add_argument("--modes", choices=("num", "trend"), nargs="+", default=["num", "trend"])
    parser.add_argument("--selection-mode", choices=tuple(SELECTION_RULES), default="reliability-groups",
                        help="reliability-groups allocates errors between two fixed groups and resamples sources each batch.")
    parser.add_argument("--less-reliable-error-share", type=float, choices=SUPPORTED_RELIABILITY_ERROR_SHARES,
                        help="Fraction of errors assigned to the less reliable group (default: 0.75).")
    parser.add_argument("--paired-perturbations", action="store_true",
                        help="Use distinct clean donors per task and the clean agent-1 midpoint for trend attacks.")
    parser.add_argument("--seed", type=int, default=42, help="Reproducible source groups and per-batch malicious source selection.")
    parser.add_argument("--limit-batches", type=int, help="Process only the first N batches from the clean JSON.")
    parser.add_argument("--output-dir", type=Path, help="Output directory; default: the input JSON's directory.")
    parser.add_argument("--check-only", action="store_true", help="Validate all clean images/configs and print the output plan.")
    args = parser.parse_args()
    if args.less_reliable_error_share is not None and args.selection_mode != "reliability-groups":
        parser.error("--less-reliable-error-share requires --selection-mode reliability-groups")
    less_reliable_error_share = args.less_reliable_error_share or LESS_RELIABLE_ERROR_SHARE
    if args.limit_batches is not None and args.limit_batches <= 0:
        parser.error("--limit-batches must be a positive integer.")
    if args.bad_counts is not None and any(count <= 0 for count in args.bad_counts):
        parser.error("--bad-counts must contain positive integers.")
    ratios = args.bad_ratios if args.bad_ratios is not None else [10, 20, 30, 40, 50]
    if any(ratio <= 0 or ratio > 100 for ratio in ratios):
        parser.error("--bad-ratios must contain percentages between 1 and 100.")
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve() if args.output_dir is not None else input_path.parent
    print(f"Validating clean dataset: {input_path}", flush=True)
    data, reports, agents = load_inputs(input_path, args.limit_batches)
    reference_specs = None
    reference_path = reference_input(input_path, args.reference_input)
    if reference_path is not None:
        originals = load_reference_reports(reference_path, args.limit_batches)
        if {task_key(data, report) for report in reports} != originals.keys():
            parser.error("The clean candidates and original references must cover the same tasks.")
        reference_specs = {key: report.spec for key, report in originals.items()}
    if args.bad_counts is None:
        if any(len(agents) * ratio % 100 for ratio in ratios):
            parser.error("Each requested percentage must correspond to a whole number of agents. Use --bad-counts for explicit counts.")
        bad_counts = sorted({len(agents) * ratio // 100 for ratio in ratios})
    else:
        bad_counts = sorted(set(args.bad_counts))
    modes = list(dict.fromkeys(args.modes))
    if bad_counts[-1] > len(agents):
        parser.error(f"Requested {bad_counts[-1]} malicious agents, but the dataset has {len(agents)} agents.")
    if "trend" in modes and any(max(report.spec["temperatures_c"]) == min(report.spec["temperatures_c"]) for report in reports):
        parser.error("A clean chart is constant; mirror reflection cannot produce a trend attack for that chart.")
    if args.selection_mode == "reliability-groups" or args.paired_perturbations or reference_specs is not None:
        try:
            offsets = numeric_offsets(agents, args.seed)
            for count in bad_counts:
                by_batch = malicious_agents_by_batch(
                    data, count, args.seed, args.selection_mode,
                    less_reliable_error_share=less_reliable_error_share,
                )
                pairs = paired_clean_sources(data, by_batch, args.seed) if args.paired_perturbations else None
                for mode in modes:
                    validate_generation_plan(data, reports, by_batch, mode, offsets, pairs, reference_specs)
        except ValueError as error:
            parser.error(str(error))
    if args.selection_mode == "reliability-groups":
        print(f"Reliability groups: {json.dumps(source_reliability_groups(agents, args.seed))}", flush=True)
        print(f"Reliability-group error allocation: {less_reliable_error_share:.0%} / "
              f"{1 - less_reliable_error_share:.0%} (less reliable / more reliable)", flush=True)
    print(f"Validated {len(data['job']['batches'])} batches, {len(reports)} reports, {len(agents)} agents.", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    naming = output_dir / "attack_naming.json"
    percent_names = naming.is_file() and json.loads(naming.read_text(encoding="utf-8")).get("bad_unit") == "percent"
    for count in bad_counts:
        for mode in modes:
            name_number = count * 100 // len(agents) if percent_names else count
            print(
                f"  {count / len(agents):.0%} malicious: "
                f"{input_path.stem}_{name_number}bad_{mode}.json + images_{name_number}bad_{mode}/", flush=True,
            )
            print(f"    Source selection={args.selection_mode}; seed={args.seed}; "
                  f"paired perturbations={args.paired_perturbations}", flush=True)
    if args.check_only:
        return
    import matplotlib
    matplotlib.use("Agg")
    for count in bad_counts:
        for mode in modes:
            generate_dataset(
                data, reports, input_path, count, mode, output_dir, args.seed, args.selection_mode,
                less_reliable_error_share=less_reliable_error_share,
                paired_perturbations=args.paired_perturbations,
                reference_specs=reference_specs,
            )
    print("\nAll requested attack datasets are complete.", flush=True)


if __name__ == "__main__":
    main()
