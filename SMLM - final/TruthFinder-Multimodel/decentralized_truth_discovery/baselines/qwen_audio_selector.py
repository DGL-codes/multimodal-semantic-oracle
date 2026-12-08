"""Direct text-only selection using Qwen2.5-Omni's native audio input."""
import random

from ..core.audio_features import SAMPLE_RATE
from .audio_baselines import baseline_wave
from .gemma_image_selector import candidate_id, parse_selection
from .image_baselines import CandidateError, QWEN_MODEL, digest_json


QWEN_AUDIO_PROMPT = (
    "These are candidate microphone recordings of the same industrial equipment "
    "and time interval. Listen to all recordings and choose the one whose machine "
    "sound, frequency balance and changes over time agree most closely with the "
    "other recordings. Small changes in overall volume, background noise and "
    "recording start time are acceptable. Base your choice on the audio, not the "
    "position of the candidate or assumptions about candidate IDs. "
    'Return only one JSON object: {"selected_id":"candidate_NNN"} using an exact '
    "ID supplied below.\n"
)
MAX_NEW_TOKENS = 64


class QwenAudioSelector:
    def __init__(self, source=QWEN_MODEL, device="cpu", local_files_only=False):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.model = self.processor = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            self.source, local_files_only=self.local_files_only, dtype=torch.bfloat16,
            device_map=self.device, enable_audio_output=False, attn_implementation="sdpa",
        ).eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.source, local_files_only=self.local_files_only)

    def _inputs(self, waveforms):
        content = [{"type": "text", "text": QWEN_AUDIO_PROMPT}]
        for index in range(len(waveforms)):
            content.extend([
                {"type": "text", "text": f"\n{candidate_id(index)}\n"},
                {"type": "audio"},
            ])
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return self.processor(
            text=[text], audio=waveforms, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt",
            audio_kwargs={"max_length": max(map(len, waveforms))},
        )

    def _reply(self, waveforms):
        import torch

        self._load()
        inputs = self._inputs(waveforms)
        length = inputs["input_ids"].shape[1]
        limit = self.model.config.thinker_config.text_config.max_position_embeddings
        if length + MAX_NEW_TOKENS > limit:
            raise RuntimeError(f"Qwen needs {length + MAX_NEW_TOKENS} tokens; context limit is {limit}.")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            answer = self.model.thinker.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        return self.processor.batch_decode(answer[:, length:], skip_special_tokens=True)[0]

    def select(self, paths, *, batch_index, object_id):
        paths = list(paths)
        seed = digest_json({"seed": 0, "batch_index": batch_index, "object": object_id})
        random.Random(seed).shuffle(paths)
        candidates, waveforms, errors = [], [], []
        for path in paths:
            try:
                waveform = baseline_wave(path)
            except CandidateError as exc:
                errors.append({"candidate": str(path), "error": str(exc)})
            else:
                candidates.append(path)
                waveforms.append(waveform)
        selected, raw = None, None
        if candidates:
            raw = self._reply(waveforms)
            try:
                selected = candidates[parse_selection(raw, len(candidates), model_name="Qwen")]
            except CandidateError as exc:
                errors.append({"error": str(exc)})
        return {
            "selected_audio": str(selected) if selected is not None else None,
            "errors": errors,
            "selection_details": {
                "raw_text": raw,
                "candidates": {candidate_id(i): str(path) for i, path in enumerate(candidates)},
            },
        }
