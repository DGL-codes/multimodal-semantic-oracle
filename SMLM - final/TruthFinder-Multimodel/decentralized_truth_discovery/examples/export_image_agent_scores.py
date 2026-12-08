"""Print and export per-batch image-agent score tables from replay results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile

import pandas as pd


COLUMNS = [
    "website",
    "image_status",
    "selection_score",
    "consistency_score",
    "source_reliability",
    "visual_consistency",
    "numeric_consistency",
    "trend_consistency",
]


def agent_order(record):
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", str(record.get("website", "")))
    ]


def format_table(records):
    rows = []
    for record in sorted(records, key=agent_order):
        row = {column: record.get(column) for column in COLUMNS}
        if row["trend_consistency"] is None:
            row["trend_consistency"] = record.get("structure_consistency")
        rows.append(row)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    for column in COLUMNS[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)
    frame[COLUMNS[:2]] = frame[COLUMNS[:2]].fillna("N/A")
    return frame.to_string(
        index=False, na_rep="N/A", float_format=lambda value: f"{value:.6f}",
    )


def export_scores(input_path, output_path):
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if input_path == output_path:
        raise ValueError("Input results and output report must have different paths.")
    with input_path.open(encoding="utf-8-sig") as handle:
        result = json.load(handle)
    batches = sorted(result["job"]["batches"], key=lambda batch: int(batch["batchIndex"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    record_count = 0
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output_path.parent, suffix=".txt.tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            for batch in batches:
                records = batch.get("image") or []
                groups = {}
                for record in records:
                    groups.setdefault(str(record.get("object", "")), []).append(record)
                sections = [f"Batch {batch['batchIndex']}"]
                for object_id, group in sorted(groups.items()):
                    if object_id:
                        sections.append(f"Object {object_id}")
                    sections.append(format_table(group))
                if not records:
                    sections.append("No image records.")
                section = "\n\n".join(sections) + "\n\n"
                handle.write(section)
                print(section, end="", flush=True)
                record_count += len(records)
            if not batches:
                handle.write("No batches.\n")
        os.replace(temporary, output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved {len(batches)} batches / {record_count} image records to {output_path}", flush=True)
    return len(batches), record_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Replay results JSON.")
    parser.add_argument("--output", required=True, type=Path, help="UTF-8 plain-text report.")
    args = parser.parse_args()
    try:
        export_scores(args.input, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Export failed: {error}\n")


if __name__ == "__main__":
    main()
