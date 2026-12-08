"""Original audio towers for the embedding-consensus baselines."""
import json
from pathlib import Path

from ..core.audio_features import AudioDataError, SAMPLE_RATE, read_audio
from .ebind_image_encoder import EBIND_MODEL, EBIND_REVISION
from .image_baselines import CandidateError, consensus_index, normalize_vector


LANGUAGEBIND_AUDIO_MODEL = "LanguageBind/LanguageBind_Audio"
LANGUAGEBIND_AUDIO_REVISION = "7aea390d580191c618631b28f4fe4ec74649cbfe"
IMAGEBIND_MODEL = "nielsr/imagebind-huge"
IMAGEBIND_REVISION = "51fc1ff707903501e60bdb2f73dd4e8818eef099"


def model_file(source, filename, revision, local_files_only):
    if isinstance(source, Path) or Path(source).is_dir():
        path = Path(source) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Model file missing: {path}")
        return path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(source, filename, revision=revision, local_files_only=local_files_only))


def baseline_wave(path):
    try:
        waveform = read_audio(path, strict=True)
    except AudioDataError as exc:
        raise CandidateError(str(exc)) from exc
    return waveform.astype("float32")


def _fbank(waveform, bands):
    import torch
    from torchaudio.compliance.kaldi import fbank

    x = torch.from_numpy(waveform).unsqueeze(0)
    return fbank(
        x - x.mean(), htk_compat=True, sample_frequency=SAMPLE_RATE, use_energy=False,
        window_type="hanning", num_mel_bins=bands, dither=0.0, frame_length=25, frame_shift=10,
    )


def _languagebind_audio_state(state, config):
    """Merge the checkpoint's audio attention LoRA weights before inference."""
    vision = {}
    encoder_prefix = "encoder.base_model.model."
    for name, tensor in state.items():
        if name.startswith("vision_model.") and not name.endswith("position_ids"):
            key = name.removeprefix("vision_model.")
            if key.startswith(encoder_prefix):
                key = "encoder." + key.removeprefix(encoder_prefix)
            vision[key] = tensor
    scale = config["lora_alpha"] / config["lora_r"]
    for layer in range(config["num_hidden_layers"]):
        for projection in ("q_proj", "k_proj", "v_proj", "out_proj"):
            prefix = f"encoder.layers.{layer}.self_attn.{projection}"
            for key in ("weight", "bias"):
                base_key = f"{prefix}.base_layer.{key}"
                if base_key in vision:
                    vision[f"{prefix}.{key}"] = vision.pop(base_key)
            a = vision.pop(prefix + ".lora_A.default.weight")
            b = vision.pop(prefix + ".lora_B.default.weight")
            weight = vision[prefix + ".weight"]
            vision[prefix + ".weight"] = weight + scale * (b @ a)
    return vision


class LanguageBindAudioEncoder:
    """LanguageBind's audio ViT, including the checkpoint's LoRA adapters."""
    def __init__(self, source=LANGUAGEBIND_AUDIO_MODEL, device="cpu", local_files_only=False):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config_path = model_file(self.source, "config.json", LANGUAGEBIND_AUDIO_REVISION, self.local_files_only)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        vision = config["vision_config"]
        if config["model_type"] != "LanguageBindAudio" or vision["add_time_attn"] or not vision["lora_r"]:
            raise ValueError("Expected the official LanguageBind Audio checkpoint with spatial LoRA.")
        checkpoint = model_file(
            self.source, "pytorch_model.bin", LANGUAGEBIND_AUDIO_REVISION, self.local_files_only,
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        audio_state = _languagebind_audio_state(state, vision)
        cfg = CLIPVisionConfig.from_dict(vision)
        cfg._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = CLIPVisionModel(cfg)
            projection = torch.nn.Linear(cfg.hidden_size, config["projection_dim"], bias=False)
            positions, width = audio_state["embeddings.position_embedding.weight"].shape
            model.embeddings.position_embedding = torch.nn.Embedding(positions, width)
        model.embeddings.position_ids = torch.arange(positions).expand(1, -1)
        model.load_state_dict(audio_state, strict=True, assign=True)
        projection.load_state_dict({"weight": state["visual_projection.weight"]}, strict=True, assign=True)
        self.projection = projection.to(self.device).eval()
        self.audio_config = vision
        self.model = model.to(self.device).eval()

    def extract(self, path):
        import torch

        waveform = baseline_wave(path)
        self._load()
        cfg = self.audio_config
        with torch.inference_mode():
            mel = _fbank(waveform, cfg["num_mel_bins"])
            length = cfg["target_length"]
            mel = mel.repeat((length + len(mel) - 1) // len(mel), 1)[:length]
            # Ten-second MIMII yields fewer than 1036 frames. The official
            # processor repeats to length and uses three identical channels.
            audio = ((mel.T - cfg["audio_mean"]) / (2 * cfg["audio_std"]))
            audio = audio.expand(1, 3, -1, -1).to(self.device)
            embeddings = self.model.embeddings
            patches = embeddings.patch_embedding(audio).flatten(2).transpose(1, 2)
            tokens = torch.cat((embeddings.class_embedding.reshape(1, 1, -1), patches), dim=1)
            tokens = tokens + embeddings.position_embedding.weight
            output = self.model.encoder(inputs_embeds=self.model.pre_layrnorm(tokens)).last_hidden_state
            vector = self.projection(self.model.post_layernorm(output[:, 0]))[0].float().cpu().numpy()
        return normalize_vector(vector).tolist()


class EBindAudioEncoder:
    """Frozen ImageBind audio embeddings with the learned EBind audio projector."""
    def __init__(self, source=EBIND_MODEL, backbone=None, device="cpu", local_files_only=False):
        self.source, self.backbone, self.device = source, backbone, device
        self.local_files_only = local_files_only
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from safetensors import safe_open
        from .ebind_audio.imagebind_model import ImageBindAudioEncoder
        from .ebind_audio.projector import MLPProjector

        checkpoint = self.backbone or model_file(
            IMAGEBIND_MODEL, "model.safetensors", IMAGEBIND_REVISION, self.local_files_only,
        )
        projector_file = model_file(self.source, "model.safetensors", EBIND_REVISION, self.local_files_only)
        with safe_open(str(checkpoint), framework="pt") as weights:
            prefix = tuple(f"modality_{section}.audio." for section in ("preprocessors", "trunks", "heads", "postprocessors"))
            audio = {key: weights.get_tensor(key) for key in weights.keys() if key.startswith(prefix)}
        with safe_open(str(projector_file), framework="pt") as weights:
            prefix = "projectors.audio."
            projector_state = {key.removeprefix(prefix): weights.get_tensor(key)
                               for key in weights.keys() if key.startswith(prefix)}
        encoder = ImageBindAudioEncoder()
        encoder.load_state_dict(encoder.filter_state_dict(audio), strict=True, assign=True)
        projector = MLPProjector(input_dim=1024, output_dim=1024, hidden_dims=[2048])
        projector.load_state_dict(projector_state, strict=True, assign=True)
        self.projector = projector.to(self.device).eval()
        self.model = encoder.to(self.device).eval()

    def extract(self, path):
        import torch
        from torch.nn.functional import pad

        waveform = baseline_wave(path)
        self._load()
        # The official sampler uses three two-second clips, inclusive of both
        # endpoints of the possible start times (0, 4, 8 s on this dataset).
        slices = [waveform[second * SAMPLE_RATE:(second + 2) * SAMPLE_RATE] for second in (0, 4, 8)]
        with torch.inference_mode():
            clips = []
            for clip in slices:
                mel = _fbank(clip, 128).T
                mel = pad(mel[:, :204], (0, max(204 - mel.shape[-1], 0)))
                clips.append((mel + 4.268) / 9.138)
            inputs = torch.stack(clips)[None, :, None, :, :].to(self.device)
            vector = self.projector(self.model(inputs).float())[0].float().cpu().numpy()
        return normalize_vector(vector).tolist()


class AudioConsensusSelector:
    def __init__(self, encoder, cache):
        self.encoder = encoder
        self.cache = cache

    def select(self, paths, *, batch_index, object_id):
        candidates, vectors, errors = [], [], []
        for path in paths:
            try:
                vector = self.cache.get(path, self.encoder.extract) if path.is_file() else self.encoder.extract(path)
            except CandidateError as exc:
                errors.append({"candidate": str(path), "error": str(exc)})
            else:
                candidates.append(path)
                vectors.append(vector)
        selected = candidates[consensus_index(vectors)] if candidates else None
        return {"selected_audio": str(selected) if selected is not None else None, "errors": errors}
