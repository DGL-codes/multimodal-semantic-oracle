"""Offline image branch of encord-team/ebind-audio-vision.

EBind freezes PE-Core-L14-336 for image/video and learns projectors for
audio/points. Images therefore use the official PE visual network directly.
The upstream implementation is pinned in ebind_pe/SOURCE.md.
"""
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path

from .image_baselines import ImageDigests, model_identity, normalize_vector, read_rgb


EBIND_MODEL = "encord-team/ebind-audio-vision"
EBIND_REVISION = "c16c21588ea034a2198f9b5e083ae7805434c198"
EBIND_CODE_REVISION = "7909701e9372353ca678b9515f9f61cf87c83c71"
PE_MODEL = "facebook/PE-Core-L14-336"
PE_REVISION = "bafb0f76541d399057e980a25947f67acec76575"
PE_FILENAME = "PE-Core-L14-336.pt"
PE_SHA256 = "0cdab5b338cbaa1e7a5dcd1b2fb4c9f4d5df1abd289564658edbab64a650e7e8"
PE_RELATIVE_PATH = Path("backbones") / "PE-Core-L14-336" / PE_FILENAME
EBIND_PREPROCESSING = "official-PIL-bilinear-resize336-center-crop-RGB-mean0.5-std0.5"


def ebind_model_identity(source):
    identity = model_identity(source)
    backbone = Path(source) / PE_RELATIVE_PATH
    if backbone.is_file():
        stat = backbone.stat()
        identity["vision_backbone"] = {
            "path": PE_RELATIVE_PATH.as_posix(), "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "expected_sha256": PE_SHA256,
        }
    return identity


def complete_ebind_bundle(folder):
    folder = Path(folder)
    return all((folder / name).is_file() and (folder / name).stat().st_size > 0
               for name in (Path("config.json"), Path("model.safetensors"), PE_RELATIVE_PATH))


class EBindImageEncoder:
    def __init__(self, source=EBIND_MODEL, device="cpu", local_files_only=False):
        self.source, self.device, self.local_files_only = source, device, local_files_only
        self.model = self.processor = None

    def _load(self):
        if self.model is not None:
            return
        import torch
        from torchvision import transforms
        from .ebind_pe.config import PE_VISION_CONFIG
        from .ebind_pe.pe import VisionTransformer

        root = Path(self.source)
        if not complete_ebind_bundle(root):
            raise FileNotFoundError(
                f"Incomplete EBind image bundle: {root}. "
                "Run scripts/download_ebind_model.py and upload the entire bundle first."
            )
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") != "ebind" or "image" not in config.get("modalities", []):
            raise ValueError("Expected the official EBind image/audio/vision configuration")
        checkpoint_path = root / PE_RELATIVE_PATH
        print(f"Verifying EBind visual backbone SHA256: {checkpoint_path}", flush=True)
        if ImageDigests()(checkpoint_path) != PE_SHA256:
            raise ValueError("EBind visual backbone SHA256 differs from its pinned official checkpoint")
        model = VisionTransformer(**asdict(PE_VISION_CONFIG["PE-Core-L14-336"]))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        state = state.get("state_dict", state.get("weights", state))
        state = {key.removeprefix("module."): value for key, value in state.items()}
        # The official PE checkpoint includes its text tower as well.
        state = {key.removeprefix("visual."): value for key, value in state.items()
                 if key.startswith("visual.")}
        model.load_state_dict(state, strict=True, assign=True)
        self.model = model.to(self.device).eval()
        # Matches EBind PEImageProcessor.from_config("PE-Core-L14-336").
        self.processor = transforms.Compose([
            transforms.Resize(336, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(336), transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])
        print("EBind image encoder loaded, frozen PE-Core-L14-336, 1024 dimensions", flush=True)

    def extract(self, path):
        import torch
        self._load()
        pixels = self.processor(read_rgb(path)).unsqueeze(0).to(self.device)
        precision = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                     if torch.device(self.device).type == "cuda" else nullcontext())
        with torch.inference_mode(), precision:
            vector = torch.nn.functional.normalize(self.model(pixels), dim=-1)[0].float().cpu().numpy()
        return normalize_vector(vector).tolist()
