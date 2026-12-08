"""Image-only adapters for consensus selection and chart transcription.

Models receive pixels only. Evaluation labels and saved drawing configurations
are handled by the experiment driver, outside these adapters.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


LANGUAGEBIND_MODEL = "LanguageBind/LanguageBind_Image"
QWEN_MODEL = "Qwen/Qwen2.5-Omni-3B"
QWEN_PROMPT = (
    "Read the temperature chart in this image. Return ONLY one JSON object with "
    'keys "dates" (ISO YYYY-MM-DD strings), "temperatures_c" (numbers), and "unit" '
    '("C"). Match each date to its plotted temperature. Convert Fahrenheit to '
    "Celsius if needed. Use the image itself, including axis labels and point "
    "annotations. Preserve all dates. Do not estimate missing dates or invent "
    'values. If the chart cannot be read reliably, return {"error":"unreadable"}.'
)


class CandidateError(ValueError):
    """An individual candidate cannot be read or interpreted."""


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def digest_json(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class ImageDigests:
    def __init__(self):
        self._values = {}

    def __call__(self, path: Path) -> str:
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._values:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            self._values[key] = digest.hexdigest()
        return self._values[key]


def model_identity(source: str) -> dict:
    path = Path(source)
    identity = {"source": source}
    if path.is_dir():
        identity["source"] = str(path.resolve())
        identity["files"] = [
            [file.name, file.stat().st_size, file.stat().st_mtime_ns]
            for file in sorted(path.iterdir()) if file.is_file()
        ]
    return identity


def runtime_versions() -> dict:
    versions = {}
    for package in ("torch", "transformers", "numpy", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


class FeatureCache:
    """Content-addressed, atomic cache shared by copied images and attack ratios."""

    def __init__(self, root: Path, namespace: dict, digests: ImageDigests, refresh=False):
        self.root = Path(root) / digest_json(namespace)
        self.digests = digests
        self.refresh = refresh
        self._seen = set()

    def get(self, path, compute):
        digest = self.digests(Path(path))
        cache_path = self.root / digest[:2] / f"{digest}.json"
        reuse = not self.refresh or digest in self._seen
        if reuse and cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = None
        else:
            payload = None
        if payload is None:
            try:
                payload = {"status": "ok", "value": compute(Path(path))}
            except CandidateError as exc:
                payload = {"status": "invalid", "error": str(exc)}
            atomic_json(cache_path, payload)
        self._seen.add(digest)
        if payload["status"] != "ok":
            raise CandidateError(payload["error"])
        return payload["value"]


def read_rgb(path):
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise CandidateError(f"Cannot decode image: {exc}") from exc


def normalize_vector(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
        raise CandidateError("Invalid image embedding")
    return vector / norm


def consensus_index(vectors):
    vectors = np.stack([normalize_vector(vector) for vector in vectors])
    if len(vectors) == 1:
        return 0
    similarities = np.clip(vectors @ vectors.T, -1.0, 1.0)
    np.fill_diagonal(similarities, 0.0)
    return int(np.argmax(similarities.sum(axis=1) / (len(vectors) - 1)))


def parse_qwen_chart(text):
    decoder = json.JSONDecoder()
    payload = None
    for position, character in enumerate(text):
        if character == "{":
            try:
                payload, _ = decoder.raw_decode(text[position:])
                break
            except ValueError:
                continue
    if not isinstance(payload, dict) or payload.get("error"):
        raise CandidateError(f"Qwen returned no readable chart JSON: {text[:300]}")
    dates, values = payload.get("dates"), payload.get("temperatures_c")
    if not isinstance(dates, list) or not isinstance(values, list) or len(dates) < 2 or len(dates) != len(values):
        raise CandidateError("Qwen returned mismatched dates and temperatures")
    if str(payload.get("unit", "")).strip().lower() not in {"c", "°c", "celsius"}:
        raise CandidateError("Qwen must return temperatures in Celsius")
    try:
        parsed = [date.fromisoformat(day).isoformat() for day in dates]
    except (ValueError, TypeError) as exc:
        raise CandidateError("Qwen returned invalid ISO dates") from exc
    if len(set(parsed)) != len(parsed):
        raise CandidateError("Qwen returned duplicate dates")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise CandidateError("Qwen returned invalid temperatures")
    pairs = sorted(zip(parsed, values))
    return {"dates": [day for day, _ in pairs], "temperatures_c": [float(value) for _, value in pairs]}


def median_index(charts):
    # Select the most common complete date grid without consulting task labels.
    grids = Counter(tuple(chart["dates"]) for chart in charts)
    grid = min(grids, key=lambda dates: (-grids[dates], dates))
    eligible = [index for index, chart in enumerate(charts) if tuple(chart["dates"]) == grid]
    values = np.array([charts[index]["temperatures_c"] for index in eligible], dtype=float)
    median = np.median(values, axis=0)
    distances = np.mean(np.abs(values - median), axis=1)
    return eligible[int(np.argmin(distances))]


class LanguageBindEncoder:
    def __init__(self, source=LANGUAGEBIND_MODEL, device="cpu", local_files_only=False):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        from transformers import CLIPConfig, CLIPModel
        raw, _ = CLIPConfig.get_config_dict(self.source, local_files_only=self.local_files_only)
        vision = raw["vision_config"]
        if raw.get("model_type") != "LanguageBindImage" or vision.get("lora_r", 0) or vision.get("add_time_attn", False):
            raise RuntimeError("Expected the official LanguageBind_Image checkpoint with no temporal attention or LoRA")
        if vision.get("num_frames", 1) != 1 or vision.get("image_size") != 224:
            raise RuntimeError("Unsupported LanguageBind image configuration")
        # Its single-image evaluation branch is exactly CLIP vision + projection.
        # Explicit config avoids the upstream dependency on Transformers 4.29 internals.
        raw = dict(raw, model_type="clip")
        config = CLIPConfig.from_dict(raw)
        model, loading = CLIPModel.from_pretrained(
            self.source, config=config, local_files_only=self.local_files_only,
            output_loading_info=True, attn_implementation="eager",
        )
        missing = loading.get("missing_keys", [])
        unexpected = [key for key in loading.get("unexpected_keys", []) if not key.endswith("position_ids")]
        if missing or unexpected or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"LanguageBind checkpoint did not load exactly: {loading}")
        self.model = model.to(self.device).eval()

    def extract(self, path):
        import torch
        import torch.nn.functional as functional
        self._load()
        image = read_rgb(path)
        pixels = torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        height, width = pixels.shape[-2:]
        short = min(height, width)
        size = (int(height * 224 / short), int(width * 224 / short))
        pixels = functional.interpolate(pixels, size=size, mode="bicubic", align_corners=False, antialias=True)
        top, left = int(round((size[0] - 224) / 2)), int(round((size[1] - 224) / 2))
        pixels = pixels[:, :, top:top + 224, left:left + 224]
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        with torch.inference_mode():
            pooled = self.model.vision_model(pixel_values=((pixels - mean) / std).to(self.device)).pooler_output
            vector = self.model.visual_projection(pooled)[0].float().cpu().numpy()
        return normalize_vector(vector).tolist()


class QwenChartExtractor:
    def __init__(self, source=QWEN_MODEL, device="cpu", local_files_only=False, max_new_tokens=1024):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.max_new_tokens = max_new_tokens
        self.model = self.processor = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            self.source, local_files_only=self.local_files_only,
            dtype=dtype, device_map=self.device, enable_audio_output=False,
        ).eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.source, local_files_only=self.local_files_only)

    def read_raw(self, path, prompt=QWEN_PROMPT):
        image = read_rgb(path)
        content = [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]
        return self.generate_reply(content, [image])

    def generate_reply(self, content, images, *, image_size=None):
        import torch
        self._load()
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        image_kwargs = {"images_kwargs": {"size": image_size}} if image_size is not None else {}
        inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt", **image_kwargs)
        length = inputs["input_ids"].shape[1]
        if image_size is not None:
            context_limit = self.model.config.thinker_config.text_config.max_position_embeddings
            if length + self.max_new_tokens > context_limit:
                raise RuntimeError(
                    f"Qwen needs {length + self.max_new_tokens} tokens for all candidates, "
                    f"exceeding its {context_limit}-token context."
                )
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        with torch.inference_mode():
            # The full Omni wrapper can access talker even with audio disabled.
            tokens = self.model.thinker.generate(
                **inputs, do_sample=False, max_new_tokens=self.max_new_tokens,
            )
        generated = tokens[:, length:]
        return self.processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

    def extract(self, path):
        raw = self.read_raw(path)
        chart = parse_qwen_chart(raw)
        return dict(chart, raw_text=raw)


class BaselineSelector:
    def __init__(self, method, extractor, cache):
        self.method, self.extractor, self.cache = method, extractor, cache

    def process_batch(self, batch, root):
        groups = {}
        for item in batch["items"]:
            groups.setdefault(item["object"], []).append(item)
        selections = {}
        for object_id, items in groups.items():
            candidates, features, errors = [], [], []
            for position, item in enumerate(sorted(items, key=lambda item: (item["agent"], item["response"])), 1):
                path = (root / item["response"]).resolve()
                print(f"  {self.method}: candidate {position}/{len(items)} ({item['agent']})", flush=True)
                try:
                    feature = self.cache.get(path, self.extractor.extract)
                except CandidateError as exc:
                    errors.append({"agent": item["agent"], "error": str(exc)})
                    continue
                candidates.append(path)
                features.append(feature)
            selected = None
            if candidates:
                index = consensus_index(features) if self.method in {"languagebind", "ebind"} else median_index(features)
                selected = str(candidates[index])
            selections[object_id] = {"selected_image": selected, "errors": errors}
        return selections
