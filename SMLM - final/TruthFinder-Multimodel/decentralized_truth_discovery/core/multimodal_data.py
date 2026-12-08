"""Read reports while treating object identifiers as opaque grouping keys."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping

import pandas as pd


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".wav"}
VIDEO_EXTENSIONS = {".mp4"}
REPORT_COLUMNS = ["website", "object", "fact", "batch_index"]
IMAGE_COLUMNS = REPORT_COLUMNS + ["asset", "parent_object"]


def response_type(item: Mapping) -> str:
    response = item.get("response")
    explicit = str(item.get("type", "")).lower()
    if explicit == "image":
        return "image"
    if explicit == "audio":
        return "audio"
    if explicit == "video":
        return "video"
    if isinstance(response, str):
        extension = Path(response).suffix.lower()
        if extension in AUDIO_EXTENSIONS:
            return "audio"
        if extension in VIDEO_EXTENSIONS:
            return "video"
    values = response.values() if isinstance(response, Mapping) else [response]
    paths = [isinstance(value, str) and Path(value).suffix.lower() in IMAGE_EXTENSIONS for value in values]
    if any(paths):
        if not all(paths):
            raise ValueError("An image response must contain only image paths.")
        return "image"
    if isinstance(response, Mapping):
        return "numeric"
    if isinstance(response, str):
        return "text"
    raise ValueError("A response must be text, a numeric mapping, image paths, a WAV path, or an MP4 path.")


def _object_key(item: Mapping, member: str | None = None) -> str:
    parent = str(item.get("object_id", item["object"]))
    return f"{parent}::{member}" if member is not None else parent


def batch_to_frames(batch: Mapping, base_dir: str | Path = ".") -> tuple[pd.DataFrame | None, ...]:
    """Route reports and resolve media paths relative to the dataset JSON file.

    Object IDs and optional mapping keys establish report identity. Chart content
    is obtained by the image extractor. Extra task metadata is ignored here.
    Audio and video use the fourth and fifth positions. In video-only batches,
    the fourth position is None.
    """
    rows = {"numeric": [], "text": [], "image": [], "audio": [], "video": []}
    batch_index = int(batch.get("batchIndex", batch.get("batch_index", 0)))
    root = Path(base_dir).resolve()
    for item in batch.get("items", []):
        kind = response_type(item)
        response = item["response"]
        common = {"website": str(item["agent"]), "batch_index": batch_index}
        if kind == "text":
            rows[kind].append(dict(common, object=_object_key(item), fact=response))
            continue
        if kind == "audio":
            if not isinstance(response, str) or Path(response).suffix.lower() not in AUDIO_EXTENSIONS:
                raise ValueError(f"An audio report must contain a single WAV path: {response!r}")
            rows[kind].append(dict(common, object=_object_key(item), fact=str((root / response).resolve())))
            continue
        if kind == "video":
            if not isinstance(response, str) or Path(response).suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError(f"A video report must contain a single MP4 path: {response!r}")
            rows[kind].append(dict(common, object=_object_key(item), fact=str((root / response).resolve())))
            continue
        members = response.items() if isinstance(response, Mapping) else [(None, response)]
        for member, value in members:
            member = str(member).upper() if member is not None else None
            row = dict(common, object=_object_key(item, member))
            if kind == "numeric":
                if isinstance(value, bool):
                    raise ValueError("Boolean values are not numeric reports.")
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError("Numeric reports must be finite.")
                rows[kind].append(dict(row, fact=number))
                continue
            if not isinstance(value, str) or Path(value).suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Invalid image path: {value!r}")
            path = Path(value)
            path = path if path.is_absolute() else root / path
            rows[kind].append(dict(row, fact=str(path.resolve()), asset=member, parent_object=str(item["object"])))
    kinds = ["numeric", "text", "image"]
    if rows["audio"] or rows["video"]:
        kinds.append("audio")
    if rows["video"]:
        kinds.append("video")
    frames = []
    for kind in kinds:
        if kind == "audio" and not rows[kind]:
            frames.append(None)
            continue
        columns = IMAGE_COLUMNS if kind == "image" else REPORT_COLUMNS
        frame = pd.DataFrame(rows[kind], columns=columns)
        if frame.duplicated(["website", "object"]).any():
            raise ValueError(f"Duplicate source/object reports in the {kind} channel.")
        frame.attrs["batch_index"] = batch_index
        frames.append(frame)
    return tuple(frames)


def load_multimodal_dataset(path: str | Path) -> list[tuple[pd.DataFrame | None, ...]]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        batches = json.load(handle)["job"]["batches"]
    indices = [int(batch["batchIndex"]) for batch in batches]
    if len(indices) != len(set(indices)):
        raise ValueError("Batch indices must be unique.")
    return [batch_to_frames(batch, path.parent) for batch in sorted(batches, key=lambda b: int(b["batchIndex"]))]
