"""Repair text-only Qwen generation and preserve verified completed baselines."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


OLD_CALL = """            tokens = self.model.generate(
                **inputs, return_audio=False, thinker_do_sample=False,
                thinker_max_new_tokens=self.max_new_tokens,
            )"""
NEW_CALL = """            # The full Omni wrapper can access talker even with audio disabled.
            tokens = self.model.thinker.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
            )"""


def patch_adapter(path):
    original = path.read_bytes()
    newline = b"\r\n" if b"\r\n" in original else b"\n"
    old = OLD_CALL.replace("\n", newline.decode()).encode()
    new = NEW_CALL.replace("\n", newline.decode()).encode()
    backup = path.with_suffix(".py.before_qwen_fix")
    if original.count(old) == 1:
        if backup.exists() and backup.read_bytes() != original:
            raise RuntimeError(f"Existing source backup differs from the adapter: {backup}")
        if not backup.exists():
            backup.write_bytes(original)
        updated = original.replace(old, new, 1)
        temporary = path.with_suffix(".py.qwen_fix.tmp")
        temporary.write_bytes(updated)
        temporary.replace(path)
    elif original.count(new) == 1 and backup.exists():
        previous = backup.read_bytes()
        if previous.count(old) != 1 or previous.replace(old, new, 1) != original:
            raise RuntimeError("Adapter differs from the expected Qwen-only fix")
        updated, original = original, previous
    else:
        raise RuntimeError("Expected the original Qwen generation call and its source backup")
    return hashlib.sha256(original).hexdigest(), hashlib.sha256(updated).hexdigest()


def migrate_completed(experiment, args, cases, old_hash, new_hash):
    migrated = 0
    for method in ("ours", "languagebind"):
        current = experiment.method_config(args, method)
        for case in cases:
            path = experiment.result_path(args.output_dir, method, case)
            if not path.is_file():
                continue
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            previous = checkpoint["configuration"]
            if checkpoint["run_status"] != "complete":
                continue
            if previous["implementation"]["image_baselines.py"] != old_hash:
                continue
            compatible = copy.deepcopy(previous)
            compatible["implementation"]["image_baselines.py"] = new_hash
            # Check model, runtime, other code, and the current dataset independently.
            if experiment.digest_json(compatible) != experiment.digest_json(current):
                raise RuntimeError(f"Other configuration changed; cannot migrate {path}")
            signature = experiment.digest_json({"data": case["signature"], "method": previous})
            if checkpoint["signature"] != signature:
                raise RuntimeError(f"Dataset changed; cannot migrate {path}")
            if len(checkpoint["tasks"]) != case["total_tasks"]:
                raise RuntimeError(f"Incomplete task records: {path}")
            backup = path.with_suffix(".json.before_qwen_fix")
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
            checkpoint["configuration"] = current
            checkpoint["signature"] = experiment.digest_json({"data": case["signature"], "method": current})
            experiment.atomic_json(path, checkpoint)
            migrated += 1
            print(f"Preserved completed {method}/{case['attack']}/{case['ratio']}%", flush=True)
    return migrated


def main():
    project = Path(__file__).resolve().parents[1]
    package = project / "decentralized_truth_discovery"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=package / "data_agent-50_WeatherPicture-300")
    parser.add_argument("--output-dir", type=Path, default=package / "examples/outputs/image_robustness")
    options = parser.parse_args()
    old_hash, new_hash = patch_adapter(package / "baselines/image_baselines.py")
    print("Patched Qwen generation. Original source saved as .py.before_qwen_fix", flush=True)

    sys.path.insert(0, str(project))
    from decentralized_truth_discovery.examples import compare_image_robustness as experiment

    records = []
    for path in sorted((options.output_dir / "predictions").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("method") in ("ours", "languagebind"):
            records.append(record)
    if not records:
        print("No existing Ours or LanguageBind checkpoints to preserve.", flush=True)
        return
    configurations = {record["method"]: record["configuration"] for record in records}
    ours = configurations.get("ours", {})
    languagebind = configurations.get("languagebind", {})
    args = SimpleNamespace(
        data_dir=options.data_dir.resolve(), clean_input=None, limit_batches=None,
        output_dir=options.output_dir.resolve(),
        attack_types=list(dict.fromkeys(record["attack"] for record in records)),
        ratios=sorted({record["malicious_ratio"] for record in records}),
        device=records[0]["configuration"]["device"],
        clip_model=ours.get("clip", {}).get("source", "openai/clip-vit-base-patch32"),
        chart_model=ours.get("chart", {}).get("source", "PaddlePaddle/PP-Chart2Table_safetensors"),
        languagebind_model=languagebind.get("model", {}).get("source", experiment.LANGUAGEBIND_MODEL),
        qwen_model=experiment.local_model_source(experiment.QWEN_MODEL, experiment.QWEN_MODEL, "Qwen2.5-Omni-3B"),
        qwen_max_new_tokens=1024,
    )
    cases = experiment.prepare_cases(args, experiment.ImageDigests())
    count = migrate_completed(experiment, args, cases, old_hash, new_hash)
    experiment.export_results(args, cases)
    print(f"Preserved {count} completed cases. Ready to restart the server launcher.", flush=True)


if __name__ == "__main__":
    main()
