#!/usr/bin/env python3
"""Rename weather attacks to percentage numbers while keeping 'bad'.

Run when generation and evaluation have finished. All sources are staged before
publishing overlapping destination names. Re-running resumes interrupted work.
"""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import tempfile


MARKER = "attack_naming.json"
STAGING = ".weather_attack_rename"


def atomic_json(path, payload):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def rewritten(data, old_images, new_images):
    for batch in data["job"]["batches"]:
        for item in batch["items"]:
            relative = PurePosixPath(item["response"])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts or relative.parts[0] not in {old_images, new_images}:
                raise ValueError(f"Unexpected image path: {item['response']!r}")
            item["response"] = PurePosixPath(new_images, *relative.parts[1:]).as_posix()
    return data


def checked(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"Migration target escapes data directory: {path}")
    return path


def move(root, source, destination):
    source, destination = checked(root, source), checked(root, destination)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    source.rename(destination)


def initial_plan(root):
    clean = json.loads((root / "pic_demo.json").read_text(encoding="utf-8"))
    agents = {item["agent"] for batch in clean["job"]["batches"] for item in batch["items"]}
    if len(agents) != 50:
        raise ValueError("This migration expects the 50-agent weather dataset")
    use_pct = all((root / f"pic_demo_{ratio}pct_{mode}.json").is_file()
                  for ratio in [10, 20, 30, 40, 50] for mode in ["num", "trend"])
    entries = []
    for ratio in [10, 20, 30, 40, 50]:
        old_suffix = f"{ratio}pct" if use_pct else f"{ratio // 2}bad"
        for mode in ["num", "trend"]:
            entry = {
                "old_json": f"pic_demo_{old_suffix}_{mode}.json",
                "old_images": f"images_{old_suffix}_{mode}",
                "new_json": f"pic_demo_{ratio}bad_{mode}.json",
                "new_images": f"images_{ratio}bad_{mode}",
            }
            data = json.loads(checked(root, entry["old_json"]).read_text(encoding="utf-8"))
            rewritten(data, entry["old_images"], entry["new_images"])
            for batch in data["job"]["batches"]:
                for item in batch["items"]:
                    relative = PurePosixPath(item["response"])
                    path = checked(root, str(Path(entry["old_images"], *relative.parts[1:])))
                    if not path.is_file():
                        raise FileNotFoundError(path)
            entries.append(entry)
    sources = {entry[key] for entry in entries for key in ("old_json", "old_images")}
    for entry in entries:
        for key in ("new_json", "new_images"):
            path = checked(root, entry[key])
            if path.exists() and entry[key] not in sources:
                raise FileExistsError(f"Unrelated destination already exists: {path}")
    return {"phase": "stage", "entries": entries}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "decentralized_truth_discovery/data_agent-50_WeatherPicture-300")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    root = args.data_dir.resolve()
    marker = root / MARKER
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("bad_unit") == "percent":
        print("Already renamed to 10bad, 20bad, 30bad, 40bad, 50bad (percentages).", flush=True)
        return
    staging = checked(root, STAGING)
    journal_path = staging / "journal.json"
    journal = json.loads(journal_path.read_text(encoding="utf-8")) if journal_path.is_file() else initial_plan(root)
    for entry in journal["entries"]:
        print(f"{entry['old_json']} -> {entry['new_json']} | {entry['old_images']} -> {entry['new_images']}", flush=True)
    if args.check_only:
        print("Validation complete.", flush=True)
        return
    staging.mkdir(exist_ok=True)
    atomic_json(journal_path, journal)
    if journal["phase"] == "stage":
        for index, entry in enumerate(journal["entries"]):
            for key in ("json", "images"):
                staged = f"{STAGING}/{index}_{key}"
                if not checked(root, staged).exists():
                    move(root, entry[f"old_{key}"], staged)
        journal["phase"] = "publish"
        atomic_json(journal_path, journal)
    for index, entry in enumerate(journal["entries"]):
        staged_images = f"{STAGING}/{index}_images"
        if checked(root, staged_images).exists():
            move(root, staged_images, entry["new_images"])
        data = json.loads(checked(root, f"{STAGING}/{index}_json").read_text(encoding="utf-8"))
        atomic_json(checked(root, entry["new_json"]), rewritten(data, entry["old_images"], entry["new_images"]))
    atomic_json(marker, {"bad_unit": "percent", "ratios": [10, 20, 30, 40, 50]})
    for index, entry in enumerate(journal["entries"]):
        checked(root, f"{STAGING}/{index}_json").unlink(missing_ok=True)
    journal_path.unlink()
    staging.rmdir()
    print("Renamed all datasets and image paths. 'bad' now denotes the percentage.", flush=True)


if __name__ == "__main__":
    main()
