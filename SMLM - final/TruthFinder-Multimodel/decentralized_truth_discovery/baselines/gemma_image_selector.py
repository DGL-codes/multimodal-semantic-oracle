"""Gemma inference and the shared direct image selection protocol."""
from __future__ import annotations

import json
from pathlib import Path
import random

from .image_baselines import CandidateError, atomic_json, digest_json, read_rgb


GEMMA_MODEL = "google/gemma-4-E4B-it"
GEMMA_PROMPT = (
    "These candidate weather charts describe the same city and date range, but some "
    "may contain corrupted temperatures or trends. Compare all candidates, their "
    "dates, temperature annotations, units, curves, and agreement with one another. "
    "Select the single original candidate that most credibly represents the accurate "
    "temperature series. Style differences alone do not imply incorrect data. "
    "Judge the current task independently, using only the content of this round's "
    "candidate images. Candidate IDs and presentation order are randomly assigned "
    "and provide no credibility information. Do not infer accuracy from IDs, "
    "positions, or selection patterns in previous tasks. "
    "Return ONLY one JSON object with the key "
    '"selected_id" containing exactly one of the supplied candidate IDs. '
    "Do not generate a replacement chart or a new temperature series."
)
ATTENTION_IMPLEMENTATIONS = {
    "": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager",
}
GEMMA_ORDER_SEED = 0
GEMMA_ORDER_RULE = "seed_batch_index_object"
GEMMA_REPLY_RULE = "json_or_exact_candidate_id_v1"


def candidate_id(index):
    return f"candidate_{index + 1:03d}"


def parse_selection(raw, count, *, model_name="Gemma"):
    valid_ids = {candidate_id(index): index for index in range(count)}
    if not isinstance(raw, str):
        raise CandidateError(f"{model_name} returned no valid selection JSON or single candidate ID")
    if raw.strip() in valid_ids:
        return valid_ids[raw.strip()]
    try:
        payload = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, TypeError) as exc:
        raise CandidateError(f"{model_name} returned no valid selection JSON") from exc
    selected = payload.get("selected_id") if isinstance(payload, dict) else None
    if not isinstance(selected, str) or selected not in valid_ids:
        raise CandidateError(f"{model_name} selected_id is outside the supplied candidate IDs")
    return valid_ids[selected]


class GemmaImageModel:
    def __init__(self, source=GEMMA_MODEL, device="cpu", local_files_only=False,
                 max_new_tokens=256, soft_tokens=1120):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.max_new_tokens, self.soft_tokens = max_new_tokens, soft_tokens
        self.model = self.processor = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoProcessor, Gemma4ForConditionalGeneration
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            self.source, local_files_only=self.local_files_only, dtype=dtype,
            device_map={"": self.device}, attn_implementation=ATTENTION_IMPLEMENTATIONS,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(self.source, local_files_only=self.local_files_only)

    def read_raw(self, paths):
        import torch
        self._load()
        content = [{"type": "text", "text": GEMMA_PROMPT}]
        for index, path in enumerate(paths):
            content.extend([
                {"type": "text", "text": candidate_id(index)},
                {"type": "image", "image": read_rgb(path)},
            ])
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, return_dict=True,
            return_tensors="pt", add_generation_prompt=True, enable_thinking=False,
            processor_kwargs={"images_kwargs": {"max_soft_tokens": self.soft_tokens}},
        ).to(self.model.device, dtype=self.model.dtype)
        length = inputs["input_ids"].shape[1]
        context_limit = self.model.config.text_config.max_position_embeddings
        if length + self.max_new_tokens > context_limit:
            raise RuntimeError(
                f"Gemma needs {length + self.max_new_tokens} tokens, exceeding its {context_limit} "
                "token context. Reduce --gemma-soft-tokens for the entire experiment."
            )
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        return self.processor.decode(tokens[0, length:], skip_special_tokens=True)


class DirectImageSelector:
    def __init__(self, model, cache_dir, configuration, digests, refresh=False, *, model_name="Gemma"):
        self.model, self.digests, self.refresh = model, digests, refresh
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) / digest_json(configuration)
        self._seen = set()

    def process_batch(self, batch, root):
        groups = {}
        for item in batch["items"]:
            groups.setdefault(str(item["object"]), []).append(item)
        selections = {}
        for object_id, items in groups.items():
            paths = [(root / item["response"]).resolve()
                     for item in sorted(items, key=lambda item: (item["agent"], item["response"]))]
            order_seed = digest_json({
                "seed": GEMMA_ORDER_SEED, "batch_index": int(batch["batchIndex"]), "object": object_id,
            })
            random.Random(order_seed).shuffle(paths)
            digests = [self.digests(path) for path in paths]
            key = digest_json(digests)
            cache_path = self.cache_dir / f"{key}.json"
            payload = None
            if (not self.refresh or key in self._seen) and cache_path.is_file():
                try:
                    payload = json.loads(cache_path.read_text(encoding="utf-8"))
                    if payload.get("candidate_digests") != digests:
                        payload = None
                except (ValueError, OSError, AttributeError):
                    payload = None
            if payload is None:
                print(f"  {self.model_name.lower()}: comparing all {len(paths)} candidates for {object_id}", flush=True)
                raw, error = None, None
                try:
                    raw = self.model.read_raw(paths)
                except CandidateError as exc:
                    error = str(exc)
                payload = {"candidate_digests": digests, "raw_text": raw, "error": error}
            self._seen.add(key)
            selected = None
            # A saved error may have been produced by an older reply parser.
            if payload["raw_text"] is not None or payload["error"] is None:
                try:
                    index = parse_selection(payload["raw_text"], len(paths), model_name=self.model_name)
                    selected = str(paths[index])
                    payload["error"] = None
                except CandidateError as exc:
                    payload["error"] = str(exc)
            atomic_json(cache_path, payload)
            selections[object_id] = {
                "selected_image": selected,
                "errors": [{"error": payload["error"]}] if payload["error"] else [],
                "selection_details": {
                    "raw_text": payload["raw_text"], "cache_file": str(cache_path),
                    "order_rule": GEMMA_ORDER_RULE, "order_seed": order_seed,
                    "candidates": [
                        {"id": candidate_id(index), "image": str(path), "sha256": digests[index]}
                        for index, path in enumerate(paths)
                    ],
                },
            }
        return selections


GemmaDirectSelector = DirectImageSelector
