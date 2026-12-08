"""Evaluate image-selection DataAcc under numeric and trend attacks.

python -m decentralized_truth_discovery.examples.compare_image_robustness --help
DataAcc measures complete-date, per-day agreement with clean agent-1 facts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
from decimal import Decimal
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from decentralized_truth_discovery.baselines.image_baselines import (
    BaselineSelector, CandidateError, FeatureCache, ImageDigests,
    LANGUAGEBIND_MODEL, LanguageBindEncoder, QWEN_MODEL,
    atomic_json, digest_json, model_identity, runtime_versions,
)
from decentralized_truth_discovery.baselines.gemma_image_selector import (
    GEMMA_ORDER_RULE, GEMMA_ORDER_SEED, GEMMA_PROMPT, GEMMA_REPLY_RULE,
    DirectImageSelector, candidate_id, parse_selection,
)
from decentralized_truth_discovery.baselines.ground_truth_evaluator import (
    GroundTruthImageScorer, TEMPERATURE_TOLERANCE_C, compare_weather_facts, weather_facts,
)
from decentralized_truth_discovery.baselines.ebind_image_encoder import (
    EBIND_MODEL, EBIND_PREPROCESSING, EBIND_CODE_REVISION, EBindImageEncoder,
    ebind_model_identity,
)
from decentralized_truth_discovery.baselines.qwen_image_selector import (
    QWEN_IMAGE_SIZE, QWEN_MAX_NEW_TOKENS, QwenImageModel,
)
from decentralized_truth_discovery.examples.dataset_reference import reference_input


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parent
METHOD_NAMES = {
    "ours": "Ours",
    "languagebind": "LanguageBind + Consensus",
    "ebind": "EBind + Consensus",
    "qwen": "Qwen2.5-Omni-3B Direct Selection",
}
EXPERIMENT_VERSION = 5
EVALUATION_METRIC = "generation_ground_truth_per_day_absolute_error"


def local_model_source(source, official, folder):
    local = PROJECT.parent / "image-models" / folder
    return str(local.resolve()) if source == official and (local / "config.json").is_file() else source


def validate_model_paths(args):
    required = []
    if "ours" in args.methods:
        required.extend([("clip_model", "--clip-model"), ("chart_model", "--chart-model")])
    if "languagebind" in args.methods:
        required.append(("languagebind_model", "--languagebind-model"))
    if "ebind" in args.methods:
        required.append(("ebind_model", "--ebind-model"))
    if "qwen" in args.methods:
        required.append(("qwen_model", "--qwen-model"))
    for attribute, flag in required:
        source = getattr(args, attribute)
        path = Path(source).expanduser()
        looks_local = source.startswith((".", "~", "/", "\\")) or "\\" in source or len(path.parts) > 2
        if path.exists():
            if not path.is_dir() or not (path / "config.json").is_file():
                raise ValueError(f"{flag} must point to a model directory containing config.json: {path.resolve()}")
            setattr(args, attribute, str(path.resolve()))
        elif looks_local:
            raise FileNotFoundError(
                f"{flag}: local model directory does not exist: {path.resolve()}\n"
                f"Working directory: {Path.cwd()}\n"
                "Pass the actual model directory, or download the weights into this directory first."
            )


def read_batches(path, limit=None):
    batches = json.loads(path.read_text(encoding="utf-8"))["job"]["batches"]
    batches = sorted(batches, key=lambda batch: int(batch["batchIndex"]))
    if limit is not None:
        batches = batches[:limit]
    if not batches or len({batch["batchIndex"] for batch in batches}) != len(batches):
        raise ValueError(f"Expected nonempty batches with unique indices: {path}")
    return batches


def report_map(batches):
    reports = {}
    for batch in batches:
        for item in batch["items"]:
            key = (int(batch["batchIndex"]), str(item["object"]), str(item["agent"]))
            if key in reports:
                raise ValueError(f"Duplicate report: {key}")
            reports[key] = item
    return reports


def image_path(root, response):
    path = Path(response)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".png":
        raise ValueError(f"Expected relative PNG path: {response!r}")
    path = (root / path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image path escapes its dataset directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing image: {path}")
    return path


def read_chart_record(root, item, digests):
    path = image_path(root, item["response"])
    relative = Path(item["response"])
    if relative.parts[:2] != ("images", item["agent"]):
        raise ValueError(f"Unexpected clean image layout: {relative}")
    spec_path = root / "agent_responses" / Path(*relative.parts[1:]).with_suffix(".json")
    record = json.loads(spec_path.read_text(encoding="utf-8"))
    spec = record["spec"]
    facts = weather_facts(dict(spec, unit=spec.get("unit", "C")))
    digest = digests(path)
    if record.get("image_sha256") not in (None, digest):
        raise ValueError(f"Clean image SHA256 does not match its generation record: {path}")
    return {"image": str(path), "digest": digest, "values": facts["temperatures_c"],
            "facts": facts, "spec_path": str(spec_path)}


def validate_reliability_metadata(metadata, by_batch, agents, bad_count):
    groups = metadata.get("source_groups")
    less_error_share = metadata.get("less_reliable_error_share")
    if (not isinstance(groups, dict) or set(groups) != {"less_reliable", "more_reliable"}
            or len(agents) < 2 or len(agents) % 2 or bad_count > len(agents) // 2
            or less_error_share not in (0.60, 0.70, 0.75)):
        raise ValueError("Expected two equal reliability groups and a 60/40, 70/30, or 75/25 error allocation up to 50% pollution")
    for sources in groups.values():
        if (not isinstance(sources, list) or not all(isinstance(source, str) for source in sources)
                or len(sources) != len(agents) // 2 or len(set(sources)) != len(sources)):
            raise ValueError("Each reliability group must contain half of the distinct sources")
    less, more = set(groups["less_reliable"]), set(groups["more_reliable"])
    if less & more or less | more != agents:
        raise ValueError("Reliability groups must partition the complete source set")
    share_percent = round(100 * less_error_share)
    quota = share_percent * bad_count
    minimum, maximum = quota // 100, (quota + 99) // 100
    if any(not minimum <= len(set(selected) & less) <= maximum for selected in by_batch.values()):
        raise ValueError(f"Malicious source lists violate the {share_percent}/{100 - share_percent} reliability-group quota")
    counts = Counter(source for selected in by_batch.values() for source in selected)
    statistics = metadata.get("per_source_statistics")
    if not isinstance(statistics, dict) or set(statistics) != agents:
        raise ValueError("Reliability metadata must include statistics for every source")
    total = len(by_batch)
    for source, record in statistics.items():
        group = "less_reliable" if source in less else "more_reliable"
        share = less_error_share if source in less else 1 - less_error_share
        expected = {
            "group": group, "total_batches": total, "corrupted_batches": counts[source],
            "correct_batches": total - counts[source], "correct_rate": (total - counts[source]) / total,
            "expected_correct_rate": 1 - share * bad_count / len(groups[group]),
        }
        if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Source statistics disagree with the saved corruption masks: {source}")


def malicious_sources(metadata, batches, agents, bad_count):
    by_batch = metadata.get("malicious_agents_by_batch")
    if by_batch is None:
        if metadata.get("selection_rule") in {"first_k_agents", "random_source_fixed", "random_per_batch", "random_reliability_groups"}:
            raise ValueError("Attack metadata must include malicious_agents_by_batch")
        # Older datasets describe one fixed source set or use the original prefix.
        fixed = metadata.get("malicious_agents", [f"agent-{i}" for i in range(1, bad_count + 1)])
        by_batch = {str(batch["batchIndex"]): fixed for batch in batches}
    if not isinstance(by_batch, dict):
        raise ValueError("malicious_agents_by_batch must map batch indices to source lists")
    result = {}
    for index, selected in by_batch.items():
        if (not isinstance(selected, list) or not all(isinstance(agent, str) for agent in selected)
                or len(selected) != bad_count or len(set(selected)) != bad_count
                or not set(selected).issubset(agents)):
            raise ValueError(f"Expected exactly {bad_count} distinct known malicious agents in batch {index}")
        result[str(index)] = set(selected)
    if any(str(batch["batchIndex"]) not in result for batch in batches):
        raise ValueError("Attack metadata is missing a batch's malicious source list")
    if metadata.get("selection_rule") == "random_source_fixed" and result:
        fixed_sources = next(iter(result.values()))
        if any(selected != fixed_sources for selected in result.values()):
            raise ValueError("Source-fixed attack metadata must use the same malicious agents in every batch")
    if metadata.get("selection_rule") == "first_k_agents":
        prefix = set(sorted(agents, key=lambda agent: int(agent[6:]))[:bad_count])
        if any(selected != prefix for selected in result.values()):
            raise ValueError("Prefix attack metadata must select the first k agents by numeric ID")
    if metadata.get("selection_rule") == "random_reliability_groups":
        validate_reliability_metadata(metadata, result, agents, bad_count)
    return result


def ground_truth_records(payload, reports):
    if "image_ground_truth" not in payload:
        return None
    records = payload["image_ground_truth"]
    if not isinstance(records, list):
        raise ValueError("image_ground_truth must be a list of per-image generation records")
    selected_batches = {key[0] for key in reports}
    indexed = {}
    for record in records:
        key = (int(record["batch_index"]), str(record["object"]), str(record["agent"]))
        if key[0] not in selected_batches:
            continue
        if key in indexed:
            raise ValueError(f"Duplicate image ground-truth record: {key}")
        indexed[key] = record
    if indexed.keys() != reports.keys():
        raise ValueError("Image ground-truth records must cover every candidate in the requested batches")
    return indexed


def paired_source_map(metadata, task_agents, batch_agents):
    if "paired_clean_agents_by_batch" not in metadata:
        return {}
    by_batch = metadata["paired_clean_agents_by_batch"]
    if not isinstance(by_batch, dict) or set(by_batch) != set(batch_agents):
        raise ValueError("Paired attacks must record their clean donors for every attack batch")
    pairs = {}
    for (index, object_id), agents in task_agents.items():
        bad = batch_agents[str(index)]
        objects = by_batch[str(index)]
        donors = objects.get(object_id) if isinstance(objects, dict) else None
        if (not isinstance(donors, dict) or set(donors) != bad
                or any(not isinstance(donor, str) or donor not in agents - bad for donor in donors.values())
                or len(set(donors.values())) != len(donors)):
            raise ValueError(f"Paired attacks need distinct clean donors for all polluted sources: {index}, {object_id}")
        pairs[(index, object_id)] = donors
    return pairs


def prepare_cases(args, digests):
    clean_path = args.clean_input or args.data_dir / "pic_demo.json"
    clean_path = clean_path.resolve()
    clean_batches = read_batches(clean_path, args.limit_batches)
    clean_reports = report_map(clean_batches)
    agents = {key[2] for key in clean_reports}
    expected_agents = {f"agent-{index}" for index in range(1, len(agents) + 1)}
    if agents != expected_agents:
        raise ValueError("Expected clean agent IDs agent-1 through agent-N")
    task_agents = defaultdict(set)
    for batch_index, object_id, agent in clean_reports:
        task_agents[(batch_index, object_id)].add(agent)
    if any(sources != agents for sources in task_agents.values()):
        raise ValueError("Every clean task must contain the same full set of agents")
    if any(len(agents) * ratio % 100 for ratio in args.ratios):
        raise ValueError("Every malicious percentage must correspond to a whole number of agents")

    clean_info, task_dates = {}, {}
    for key, item in clean_reports.items():
        info = read_chart_record(clean_path.parent, item, digests)
        date_grid = tuple(info["facts"]["dates"])
        if key[:2] in task_dates and task_dates[key[:2]] != date_grid:
            raise ValueError(f"Clean sources disagree on the chart dates: {key[:2]}")
        task_dates[key[:2]] = date_grid
        clean_info[key] = info
    reference_path = reference_input(clean_path, getattr(args, "reference_input", None))
    reference_keys = {(*key, "agent-1") for key in task_agents}
    if reference_path is None:
        reference_info = {key: clean_info[key] for key in reference_keys}
    else:
        original_reports = report_map(read_batches(reference_path, args.limit_batches))
        if original_reports.keys() != reference_keys:
            raise ValueError(f"Expected one original agent-1 reference per candidate task: {reference_path}")
        reference_info = {key: read_chart_record(reference_path.parent, item, digests)
                          for key, item in original_reports.items()}
        for key, info in clean_info.items():
            original = reference_info[(*key[:2], "agent-1")]
            if not compare_weather_facts(info["facts"], original["facts"])["correct"]:
                raise ValueError(f"Clean candidate exceeds the original reference tolerance: {info['image']}")
    reference = {"tasks": [
        {"batch_index": key[0], "object": key[1], "agent": key[2],
         "image": info["image"], "image_digest": info["digest"], "spec_path": info["spec_path"], **info["facts"]}
        for key, info in sorted(reference_info.items())
    ]}
    reference_tasks = {(task["batch_index"], task["object"]): task for task in reference["tasks"]}

    cases = []
    naming_file = args.data_dir / "attack_naming.json"
    percent_names = naming_file.is_file() and json.loads(naming_file.read_text(encoding="utf-8")).get("bad_unit") == "percent"
    for attack in args.attack_types:
        for ratio in args.ratios:
            bad_count = len(agents) * ratio // 100
            path = clean_path if ratio == 0 else args.data_dir / f"pic_demo_{bad_count}bad_{attack}.json"
            if ratio and percent_names:
                path = args.data_dir / f"pic_demo_{ratio}bad_{attack}.json"
            ratio_path = args.data_dir / f"pic_demo_{ratio}pct_{attack}.json"
            if ratio and not percent_names and ratio_path.is_file():
                path = ratio_path
            batches = read_batches(path, args.limit_batches)
            reports = report_map(batches)
            if reports.keys() != clean_reports.keys():
                raise ValueError(f"Clean and attack datasets must contain identical source/task reports: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            saved_facts = ground_truth_records(payload, reports)
            metadata = payload.get("attack_metadata", {}) if ratio else {}
            batch_agents = malicious_sources(metadata, batches, agents, bad_count)
            pairs = paired_source_map(metadata, task_agents, batch_agents)
            if pairs and saved_facts is None:
                raise ValueError(f"Paired attacks require per-image generation records: {path}")
            numeric_offsets = {}
            if attack == "num" and ratio:
                numeric_offsets = metadata.get("numeric_offsets_c", {})
                malicious_agents = set().union(*batch_agents.values())
                if metadata.get("selection_rule") in {"first_k_agents", "random_source_fixed", "random_per_batch", "random_reliability_groups"} and "numeric_offsets_c" not in metadata:
                    raise ValueError(f"Numeric attacks must record numeric_offsets_c: {path}")
                if "numeric_offsets_c" in metadata and set(numeric_offsets) != malicious_agents:
                    raise ValueError(f"Numeric offset metadata must cover every malicious agent: {path}")
                if any(offset not in {-5.0, 5.0} for offset in numeric_offsets.values()):
                    raise ValueError(f"Numeric offsets must be +5 or -5 Celsius: {path}")
            labels, bindings, signature_rows, ground_truth = {}, {}, [], {}
            for key, item in reports.items():
                candidate = image_path(path.parent, item["response"])
                content_digest = digests(candidate)
                values = clean_info[key]["values"]
                facts = clean_info[key]["facts"]
                malicious = key[2] in batch_agents[str(key[0])]
                if malicious:
                    offset = numeric_offsets.get(key[2], 5.0)
                    base_values = values
                    if pairs:
                        donor = pairs[key[:2]][key[2]]
                        base_values = [Decimal(str(value)) for value in clean_info[(*key[:2], donor)]["values"]]
                        offset = Decimal(str(offset))
                    if attack == "num":
                        corrupted = [value + offset for value in base_values]
                    else:
                        anchor = reference_tasks[key[:2]]["temperatures_c"] if pairs else values
                        if pairs:
                            anchor = [Decimal(str(value)) for value in anchor]
                        mirror_sum = min(anchor) + max(anchor)
                        corrupted = [mirror_sum - value for value in base_values]
                    corrupted = list(map(float, corrupted)) if pairs else [round(value, 1) for value in corrupted]
                    facts = dict(facts, temperatures_c=corrupted)
                    correct = bool(np.allclose(values, corrupted, rtol=0.0, atol=1e-8))
                    if not correct and content_digest == clean_info[key]["digest"]:
                        raise ValueError(f"Attack image still equals its clean counterpart; regenerate dataset: {candidate}")
                else:
                    correct = True
                    if content_digest != clean_info[key]["digest"]:
                        raise ValueError(f"Honest image differs from its clean counterpart: {candidate}")
                binding = (key[0], key[1], str(candidate))
                if binding in labels:
                    raise ValueError(f"Image reused for multiple agents in one task: {candidate}")
                source = "clean_generation_spec" if not malicious else "reconstructed_attack_metadata"
                record_path = clean_info[key]["spec_path"] if not malicious else str(path)
                if saved_facts is not None:
                    saved = saved_facts[key]
                    if saved["image"] != item["response"] or saved["image_sha256"] != content_digest:
                        raise ValueError(f"Image SHA256 or path does not match its generation record: {candidate}")
                    recorded_facts = weather_facts(saved["facts"])
                    if recorded_facts != facts:
                        raise ValueError(f"Saved image facts disagree with the generation metadata: {candidate}")
                    facts, source, record_path = recorded_facts, "saved_image_ground_truth", str(path)
                correct = compare_weather_facts(facts, reference_tasks[key[:2]])["correct"]
                if (pairs or metadata.get("selection_rule") == "random_reliability_groups") and correct == malicious:
                    raise ValueError(f"Generated image accuracy disagrees with its corruption label: {candidate}")
                labels[binding] = correct
                bindings[binding] = key[2]
                ground_truth[binding] = {"image_sha256": content_digest, "facts": facts,
                                         "source": source, "record_path": record_path}
                signature_rows.append([*key, str(candidate), content_digest, facts, source])
            signature = digest_json({"version": EXPERIMENT_VERSION, "rows": signature_rows, "reference": reference})
            cases.append({
                "attack": attack, "ratio": ratio, "path": path, "batches": batches,
                "labels": labels, "bindings": bindings, "signature": signature,
                "total_tasks": len(task_agents), "reference": reference, "ground_truth": ground_truth,
            })
            print(f"Validated {attack} {ratio}%: {len(batches)} batches, {len(task_agents)} tasks", flush=True)
    return cases


class CachedChartExtractor:
    def __init__(self, extractor, cache):
        self.extractor, self.cache = extractor, cache

    def compute(self, path):
        from decentralized_truth_discovery.core.chart_images import ChartDataError
        print(f"  ours: extracting {path.parent.name}/{path.name}", flush=True)
        try:
            features = self.extractor.extract(path)
        except ChartDataError as exc:
            raise CandidateError(str(exc)) from exc
        vector = np.asarray(features.vector, dtype=float)
        norm = np.linalg.norm(vector)
        if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise CandidateError("Invalid image embedding.")
        return {"vector": vector.tolist(), "table": features.table}

    def extract(self, path):
        from decentralized_truth_discovery.core.chart_images import ChartDataError, ChartFeatures
        from decentralized_truth_discovery.core.chart_tables import parse_chart_table
        try:
            payload = self.cache.get(path, self.compute)
        except CandidateError as exc:
            raise ChartDataError(str(exc)) from exc
        table = parse_chart_table(payload["table"])
        return ChartFeatures(np.array(payload["vector"]), table.coordinates, table.values, payload["table"], table)


class OursSelector:
    def __init__(self, args, cache):
        from decentralized_truth_discovery.core.chart_images import ClipChartTableExtractor
        self.args = args
        self.extractor = CachedChartExtractor(ClipChartTableExtractor(
            clip_model=args.clip_model, chart_model=args.chart_model,
            device=args.device, local_files_only=args.local_files_only,
        ), cache)
        self.finder = None

    def start_case(self, state=None):
        from decentralized_truth_discovery.core import SemanticTruthFinder
        self.finder = SemanticTruthFinder(use_sbert=False, enable_zk_proof=False, image_extractor=self.extractor)
        if state is not None:
            self.finder.source_state = copy.deepcopy(state)

    def process_batch(self, batch, root):
        from decentralized_truth_discovery.core.multimodal_data import batch_to_frames
        _, _, output = self.finder.process_batch(*batch_to_frames(batch, root))
        selections = {}
        for object_id, group in output.groupby("object", sort=False):
            selected = group["global_truth"].dropna()
            errors = [
                {"agent": row.website, "error": str(row.image_error)}
                for row in group.itertuples() if row.image_status == "invalid"
            ]
            selections[str(object_id)] = {
                "selected_image": str(selected.iloc[0]) if len(selected) else None,
                "errors": errors,
            }
        return selections


def evaluator_config(args):
    implementation = PACKAGE / "baselines/ground_truth_evaluator.py"
    return {
        "metric": EVALUATION_METRIC,
        "temperature_tolerance_c": TEMPERATURE_TOLERANCE_C,
        "comparison": "all_days_less_than_or_equal",
        "reference_source": "clean_agent-1_saved_dates_and_temperatures",
        "candidate_source": "hash_bound_generation_records_or_legacy_attack_reconstruction",
        "date_rule": "exact_unique_date_set", "unit": "C",
        "implementation": {implementation.name: hashlib.sha256(implementation.read_bytes()).hexdigest()},
    }


def method_config(args, method):
    config = {"version": EXPERIMENT_VERSION, "method": method, "runtime": runtime_versions(), "device": args.device}
    config["evaluation"] = evaluator_config(args)
    implementation = [PACKAGE / "baselines/image_baselines.py", Path(__file__),
                      PACKAGE / "baselines/gemma_image_selector.py",
                      PACKAGE / "baselines/ground_truth_evaluator.py",
                      PACKAGE / "core/chart_images.py", PACKAGE / "core/chart_tables.py",
                      PACKAGE / "core/semantic_truth_finder.py"]
    if method == "ours":
        config.update(clip=model_identity(args.clip_model), chart=model_identity(args.chart_model))
    elif method == "languagebind":
        config.update(model=model_identity(args.languagebind_model), preprocessing="official-tensor-resize224-center-crop-antialias")
    elif method == "ebind":
        config.update(
            model=ebind_model_identity(getattr(args, "ebind_model", EBIND_MODEL)), preprocessing=EBIND_PREPROCESSING,
            selection="maximum_mean_pairwise_cosine_excluding_self",
            backbone="facebook/PE-Core-L14-336", code_revision=EBIND_CODE_REVISION,
            precision="bfloat16_autocast" if str(args.device).startswith("cuda") else "float32",
        )
        implementation.extend([PACKAGE / "baselines/ebind_image_encoder.py",
                               *sorted((PACKAGE / "baselines/ebind_pe").glob("*.py"))])
    elif method == "qwen":
        config.update(
            model=model_identity(getattr(args, "qwen_model", QWEN_MODEL)), prompt=GEMMA_PROMPT,
            max_new_tokens=QWEN_MAX_NEW_TOKENS, image_size=QWEN_IMAGE_SIZE, do_sample=False,
            order_seed=GEMMA_ORDER_SEED, order_rule=GEMMA_ORDER_RULE, reply_rule=GEMMA_REPLY_RULE,
            selection="all_candidates_one_conversation", audio_output=False,
        )
        implementation.append(PACKAGE / "baselines/qwen_image_selector.py")
    else:
        raise ValueError(f"Unknown selection method: {method}")
    config["implementation"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in implementation}
    return config


def result_path(output_dir, method, case):
    return output_dir / "predictions" / f"{method}_{case['attack']}_{case['ratio']}pct.json"


def load_checkpoint(path, signature):
    if not path.is_file():
        return None
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    return checkpoint if checkpoint.get("signature") == signature else None


def run_case(selector, method, case, args, config):
    signature = digest_json({"data": case["signature"], "method": config})
    path = result_path(args.output_dir, method, case)
    checkpoint = None if args.refresh else load_checkpoint(path, signature)
    if checkpoint is not None and checkpoint["run_status"] == "complete":
        print(f"Reusing completed {method}/{case['attack']}/{case['ratio']}%", flush=True)
        return
    if checkpoint is None:
        checkpoint = {
            "signature": signature, "method": method, "attack": case["attack"], "malicious_ratio": case["ratio"],
            "configuration": config, "input": str(case["path"]), "run_status": "running",
            "completed_batches": 0, "total_tasks": case["total_tasks"], "tasks": [], "source_state": None,
        }
    if method == "ours":
        selector.start_case(checkpoint["source_state"])
    for position in range(checkpoint["completed_batches"], len(case["batches"])):
        batch = case["batches"][position]
        print(f"{method} | {case['attack']} | {case['ratio']}% | batch {position + 1}/{len(case['batches'])}", flush=True)
        selections = selector.process_batch(batch, case["path"].parent)
        # Every expected task remains in the denominator, including failed selections.
        for object_id in dict.fromkeys(str(item["object"]) for item in batch["items"]):
            selection = selections.get(object_id, {"selected_image": None, "errors": []})
            chosen = selection["selected_image"]
            binding = (int(batch["batchIndex"]), object_id, str(Path(chosen).resolve())) if chosen else None
            if chosen and binding not in case["labels"]:
                raise ValueError(f"Method selected an image outside its candidate set: {chosen}")
            checkpoint["tasks"].append({
                "batch_index": int(batch["batchIndex"]), "object": object_id,
                "selected_image": chosen, "selected_agent": case["bindings"].get(binding),
                "correct": None, "errors": selection["errors"],
                "selection_details": selection.get("selection_details"),
            })
        checkpoint["completed_batches"] = position + 1
        if method == "ours":
            checkpoint["source_state"] = selector.finder.source_state
        checkpoint["run_status"] = "complete" if position + 1 == len(case["batches"]) else "running"
        atomic_json(path, checkpoint)


def evaluation_identity(reference, configuration):
    return dict(configuration, reference_signature=digest_json(reference["tasks"]))


def score_case(checkpoint, reference, scorer, path):
    identity = evaluation_identity(reference, checkpoint["configuration"]["evaluation"])
    if checkpoint.get("evaluation") == identity:
        return
    identity_digest = digest_json(identity)
    reference_tasks = {(task["batch_index"], task["object"]): task for task in reference["tasks"]}
    for task in checkpoint["tasks"]:
        if task.get("evaluation_signature") == identity_digest:
            continue
        facts = reference_tasks.get((task["batch_index"], task["object"]))
        if facts is None:
            raise ValueError("Task has no clean agent-1 reference")
        task.update(reference_image=facts["image"], reference_agent="agent-1",
                    reference_dates=facts["dates"], reference_temperatures_c=facts["temperatures_c"],
                    comparison_error=None, correct=False, evaluation_status="selection_failed")
        if task["selected_image"]:
            task.update(scorer.compare(task["selected_image"], facts))
        else:
            task["comparison_error"] = "No candidate image was selected"
        task["evaluation_signature"] = identity_digest
        # Persist each evaluated task so an interrupted evaluation can resume.
        atomic_json(path, checkpoint)
    checkpoint["evaluation"] = identity
    atomic_json(path, checkpoint)


def load_saved_comparisons(args, cases, digests):
    """Validate prior runs while retaining their original model/code provenance."""
    saved, sources = {}, []
    directories = [args.output_dir, *args.comparison_dir]
    for method in METHOD_NAMES:
        if method in args.methods and not args.plot_only:
            continue
        for case in cases:
            paths = [result_path(directory, method, case) for directory in directories]
            paths = list(dict.fromkeys(path for path in paths if path.is_file()))
            if not paths:
                continue
            # The main output directory takes precedence over supplemental directories.
            path = paths[0]
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            configuration = checkpoint["configuration"]
            signature = digest_json({"data": case["signature"], "method": configuration})
            if (checkpoint.get("signature") != signature or checkpoint.get("run_status") != "complete"
                    or configuration.get("method") != method
                    or checkpoint.get("method") != method or checkpoint.get("attack") != case["attack"]
                    or checkpoint.get("malicious_ratio") != case["ratio"]):
                raise ValueError(f"Saved comparison has changed inputs or is incomplete: {path}")
            if (configuration.get("evaluation") != evaluator_config(args)
                    or checkpoint.get("evaluation") != evaluation_identity(case["reference"], configuration["evaluation"])):
                raise ValueError(f"Saved comparison uses a different evaluation protocol or reference: {path}")
            references = {(task["batch_index"], task["object"]): task for task in case["reference"]["tasks"]}
            keys = [(task["batch_index"], task["object"]) for task in checkpoint["tasks"]]
            if (len(keys) != len(references) or set(keys) != set(references)
                    or checkpoint.get("total_tasks") != case["total_tasks"]):
                raise ValueError(f"Saved comparison has an incorrect task list: {path}")
            scorer = GroundTruthImageScorer(case["ground_truth"], digests)
            for task, key in zip(checkpoint["tasks"], keys):
                correct, status = False, "selection_failed"
                if task["selected_image"]:
                    binding = (*key, str(Path(task["selected_image"]).resolve()))
                    if task.get("selected_agent") != case["bindings"].get(binding) or binding not in case["bindings"]:
                        raise ValueError(f"Saved selection is outside its candidate set: {path}, {key}")
                    verified = scorer.compare(task["selected_image"], references[key])
                    correct, status = verified["correct"], verified["evaluation_status"]
                if type(task.get("correct")) is not bool or task["correct"] != correct or task.get("evaluation_status") != status:
                    raise ValueError(f"Saved comparison score disagrees with generation facts: {path}, {key}")
            saved[(method, case["attack"], case["ratio"])] = checkpoint
            sources.append({"method": method, "attack": case["attack"], "ratio": case["ratio"],
                            "path": str(path), "signature": signature, "configuration": configuration})
            print(f"Verified saved comparison: {method} {case['attack']} {case['ratio']}% ({path})", flush=True)
    return saved, sources


def reparse_gemma_results(args, cases, digests):
    """Reinterpret saved replies and score against the original, validated inputs."""
    parser_path = PACKAGE / "baselines/gemma_image_selector.py"
    parser_identity = {
        "rule": GEMMA_REPLY_RULE,
        "implementation_sha256": hashlib.sha256(parser_path.read_bytes()).hexdigest(),
    }
    prepared, configurations = [], {}
    for method in (*METHOD_NAMES, "gemma"):
        for case in cases:
            path = result_path(args.output_dir, method, case)
            if method in {"ebind", "qwen"} and not path.is_file():
                continue
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            configuration = checkpoint["configuration"]
            signature = digest_json({"data": case["signature"], "method": configuration})
            if checkpoint.get("signature") != signature or checkpoint.get("run_status") != "complete":
                raise ValueError(f"Saved checkpoint is incomplete or its dataset has changed: {path}")
            task_images = defaultdict(set)
            for binding in case["bindings"]:
                task_images[binding[:2]].add(binding[2])
            expected_tasks = set(task_images)
            actual_tasks = [(task["batch_index"], task["object"]) for task in checkpoint["tasks"]]
            if (len(actual_tasks) != len(expected_tasks) or set(actual_tasks) != expected_tasks
                    or checkpoint["total_tasks"] != len(expected_tasks)):
                raise ValueError(f"Saved checkpoint has an incorrect task list: {path}")
            if configuration.get("evaluation") != evaluator_config(args):
                raise ValueError(f"Saved checkpoint uses a different evaluation protocol: {path}")
            if method == "gemma":
                tasks = []
                for task in checkpoint["tasks"]:
                    key = (task["batch_index"], task["object"])
                    details = task["selection_details"]
                    candidates = details["candidates"]
                    expected_images = task_images[key]
                    images = [str(Path(candidate["image"]).resolve()) for candidate in candidates]
                    if (len(images) != len(expected_images) or set(images) != expected_images
                            or [candidate["id"] for candidate in candidates]
                            != [candidate_id(index) for index in range(len(candidates))]):
                        raise ValueError(f"Saved Gemma candidate mapping differs from the dataset: {path}, {key}")
                    if any(digests(Path(image)) != candidate["sha256"]
                           for image, candidate in zip(images, candidates)):
                        raise ValueError(f"Saved Gemma candidate hash differs from the image: {path}, {key}")
                    selected, errors = None, []
                    try:
                        selected = images[parse_selection(details["raw_text"], len(images))]
                    except CandidateError as exc:
                        errors = [{"error": str(exc)}]
                    binding = (*key, selected)
                    tasks.append({
                        "batch_index": key[0], "object": key[1], "selected_image": selected,
                        "selected_agent": case["bindings"].get(binding), "correct": None,
                        "errors": errors, "selection_details": details,
                    })
                checkpoint["tasks"] = tasks
                checkpoint.pop("evaluation", None)
                checkpoint.setdefault("reply_reparsing", {"original_signature": signature})
                configuration["reply_parser"] = parser_identity
                checkpoint["signature"] = digest_json({"data": case["signature"], "method": configuration})
                prepared.append((case, checkpoint, path))
            configurations[(method, case["attack"], case["ratio"])] = configuration
    # Validate every requested checkpoint before publishing corrected predictions.
    for case, checkpoint, path in prepared:
        scorer = GroundTruthImageScorer(case["ground_truth"], digests)
        score_case(checkpoint, case["reference"], scorer, path)
        print(f"Reparsed Gemma {case['attack']} {case['ratio']}% from saved replies", flush=True)
    export_results(args, cases, configurations)
    print("Saved-reply reparsing and evaluation are complete.", flush=True)


def export_results(args, cases, configurations=None):
    rows = []
    for method in METHOD_NAMES:
        for case in cases:
            key = (method, case["attack"], case["ratio"])
            checkpoint = getattr(args, "saved_results", {}).get(key)
            if checkpoint is not None:
                config = checkpoint["configuration"]
            else:
                config = configurations.get(key) if configurations is not None else method_config(args, method)
                if config is None:
                    continue
                signature = digest_json({"data": case["signature"], "method": config})
                checkpoint = load_checkpoint(result_path(args.output_dir, method, case), signature)
            if checkpoint is None or checkpoint["run_status"] != "complete":
                continue
            if "evaluation" not in checkpoint:
                continue
            if checkpoint.get("evaluation") != evaluation_identity(case["reference"], config["evaluation"]):
                continue
            total = case["total_tasks"]
            if len(checkpoint["tasks"]) != total:
                raise ValueError("Completed checkpoint has an incorrect task count")
            correct = sum(task["correct"] for task in checkpoint["tasks"])
            rows.append({"attack": case["attack"], "malicious_ratio_pct": case["ratio"], "method": method,
                         "correct_tasks": correct, "total_tasks": total, "DataAcc": correct / total,
                         "selection_failures": sum(task["evaluation_status"] == "selection_failed" for task in checkpoint["tasks"]),
                         "fact_mismatches": sum(task["evaluation_status"] in {"temperature_mismatch", "date_mismatch"} for task in checkpoint["tasks"])})
    if not rows:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "data_accuracy.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(args.attack_types), figsize=(6.5 * len(args.attack_types), 4.8), squeeze=False)
    styles = {"ours": ("#2563eb", "o"), "languagebind": ("#e58a24", "s"),
              "ebind": ("#9b4bcc", "D"), "qwen": ("#c43f54", "v")}
    for axis, attack in zip(axes[0], args.attack_types):
        for method, label in METHOD_NAMES.items():
            observed = {row["malicious_ratio_pct"]: row["DataAcc"] for row in rows if row["attack"] == attack and row["method"] == method}
            if observed:
                color, marker = styles[method]
                axis.plot(args.ratios, [observed.get(ratio, np.nan) for ratio in args.ratios],
                          label=label, color=color, marker=marker, linewidth=2, markersize=6)
        axis.set_title("Numeric attack" if attack == "num" else "Trend attack")
        axis.set_xlabel("Malicious ratio (%)")
        axis.set_ylabel("DataAcc")
        axis.set_xticks(args.ratios)
        axis.set_ylim(-0.02, 1.02)
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=8, loc="best")
    figure.tight_layout()
    figure.savefig(args.output_dir / "data_accuracy.png", dpi=220)
    plt.close(figure)
    print(f"Saved {csv_path} and data_accuracy.png", flush=True)
    for attack in args.attack_types:
        print(f"\n{attack}: DataAcc", flush=True)
        print("ratio  " + "  ".join(f"{method:>12}" for method in METHOD_NAMES), flush=True)
        for ratio in args.ratios:
            values = []
            for method in METHOD_NAMES:
                value = next((row["DataAcc"] for row in rows if row["attack"] == attack and row["malicious_ratio_pct"] == ratio and row["method"] == method), None)
                values.append(f"{value:12.4f}" if value is not None else f"{'pending':>12}")
            print(f"{ratio:>3}%   " + "  ".join(values), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PACKAGE / "data_agent-50_WeatherPicture-300")
    parser.add_argument("--clean-input", type=Path, help="Clean pic_demo.json; default: DATA_DIR/pic_demo.json")
    parser.add_argument("--reference-input", type=Path, help="Original chart manifest. Defaults to the dataset's reference manifest.")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE / "examples/outputs/image_robustness_ground_truth")
    parser.add_argument("--cache-dir", type=Path, help="Shared content cache; default: OUTPUT_DIR/cache")
    parser.add_argument("--ratios", nargs="+", type=int, default=[0, 10, 20, 30, 40, 50])
    parser.add_argument("--attack-types", nargs="+", choices=("num", "trend"), default=["num", "trend"])
    parser.add_argument("--methods", nargs="+", choices=tuple(METHOD_NAMES), default=list(METHOD_NAMES))
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0, etc.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--chart-model", default="PaddlePaddle/PP-Chart2Table_safetensors")
    parser.add_argument("--languagebind-model", default=LANGUAGEBIND_MODEL)
    parser.add_argument("--ebind-model", default=EBIND_MODEL)
    parser.add_argument("--qwen-model", default=QWEN_MODEL)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Validate datasets without model inference")
    parser.add_argument("--plot-only", action="store_true", help="Export matching completed checkpoints")
    parser.add_argument("--include-saved-results", action="store_true",
                        help="Include validated saved runs for unselected methods, or for all methods with --plot-only")
    parser.add_argument("--comparison-dir", type=Path, action="append", default=[],
                        help="Additional prior result directory, e.g. a separately saved 0%% run")
    parser.add_argument("--reparse-gemma", action="store_true",
                        help="Reparse historical Gemma replies without model inference")
    parser.add_argument("--refresh", action="store_true", help="Recompute predictions and cached extractions")
    args = parser.parse_args(argv)
    if any(ratio < 0 or ratio > 100 for ratio in args.ratios):
        parser.error("Ratios must be between 0 and 100")
    if args.limit_batches is not None and args.limit_batches <= 0:
        parser.error("--limit-batches must be positive")
    if args.reparse_gemma and (args.refresh or args.plot_only or args.check_only):
        parser.error("--reparse-gemma must be used separately from --refresh, --plot-only and --check-only")
    if args.comparison_dir and not args.include_saved_results:
        parser.error("--comparison-dir requires --include-saved-results")
    if args.reparse_gemma and args.include_saved_results:
        parser.error("--reparse-gemma must be used separately from --include-saved-results")
    args.data_dir, args.output_dir = args.data_dir.resolve(), args.output_dir.resolve()
    args.clip_model = local_model_source(args.clip_model, "openai/clip-vit-base-patch32", "clip-vit-base-patch32")
    args.chart_model = local_model_source(args.chart_model, "PaddlePaddle/PP-Chart2Table_safetensors", "PP-Chart2Table_safetensors")
    args.languagebind_model = local_model_source(args.languagebind_model, LANGUAGEBIND_MODEL, "LanguageBind_Image")
    args.ebind_model = local_model_source(args.ebind_model, EBIND_MODEL, "ebind-audio-vision")
    args.qwen_model = local_model_source(args.qwen_model, QWEN_MODEL, "Qwen2.5-Omni-3B")
    args.comparison_dir = [path.resolve() for path in args.comparison_dir]
    if any(not path.is_dir() for path in args.comparison_dir):
        parser.error("Every --comparison-dir must be an existing result directory")
    args.cache_dir = args.cache_dir.resolve() if args.cache_dir else args.output_dir / "cache"
    args.ratios = sorted(set(args.ratios))
    args.attack_types, args.methods = list(dict.fromkeys(args.attack_types)), list(dict.fromkeys(args.methods))
    if not args.check_only and not args.plot_only and not args.reparse_gemma:
        validate_model_paths(args)
    digests = ImageDigests()
    cases = prepare_cases(args, digests)
    if args.check_only:
        print("All requested datasets and their original chart references passed validation.", flush=True)
        return
    if args.reparse_gemma:
        reparse_gemma_results(args, cases, digests)
        return
    if args.include_saved_results:
        args.saved_results, sources = load_saved_comparisons(args, cases, digests)
        atomic_json(args.output_dir / "comparison_sources.json", sources)
    import torch
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    if args.plot_only:
        export_results(args, cases, configurations={} if args.include_saved_results else None)
        return
    # Each selector receives only candidate batches and image paths.
    for method in args.methods:
        config = method_config(args, method)
        if method == "ours":
            cache = FeatureCache(args.cache_dir / "ours", config, digests, refresh=args.refresh)
            selector = OursSelector(args, cache)
        elif method == "languagebind":
            cache = FeatureCache(args.cache_dir / method, config, digests, refresh=args.refresh)
            selector = BaselineSelector(method, LanguageBindEncoder(
                args.languagebind_model, args.device, args.local_files_only,
            ), cache)
        elif method == "ebind":
            cache = FeatureCache(args.cache_dir / method, config, digests, refresh=args.refresh)
            selector = BaselineSelector(method, EBindImageEncoder(
                args.ebind_model, args.device, args.local_files_only,
            ), cache)
        else:
            selector = DirectImageSelector(
                QwenImageModel(args.qwen_model, args.device, args.local_files_only),
                args.cache_dir / method, config, digests, refresh=args.refresh, model_name="Qwen",
            )
        try:
            for case in cases:
                run_case(selector, method, case, args, config)
        finally:
            del selector
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    for method in args.methods:
        config = method_config(args, method)
        for case in cases:
            path = result_path(args.output_dir, method, case)
            signature = digest_json({"data": case["signature"], "method": config})
            checkpoint = load_checkpoint(path, signature)
            if checkpoint is None or checkpoint["run_status"] != "complete":
                raise RuntimeError(f"Selection checkpoint is incomplete or changed: {path}")
            scorer = GroundTruthImageScorer(case["ground_truth"], digests)
            score_case(checkpoint, case["reference"], scorer, path)
            export_results(args, cases)
    print("\nAll requested image DataAcc experiments are complete.", flush=True)


if __name__ == "__main__":
    main()
