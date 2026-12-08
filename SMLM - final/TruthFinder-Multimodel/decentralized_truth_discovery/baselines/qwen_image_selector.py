"""Compare all candidates in a single Qwen2.5-Omni text-only reply."""
from __future__ import annotations

from .gemma_image_selector import GEMMA_PROMPT, candidate_id
from .image_baselines import QWEN_MODEL, QwenChartExtractor, read_rgb


# Qwen uses one visual token per merged 28×28 patch. Cap each image at 512
# tokens so that 50 candidates and their labels fit the model's 32K context.
QWEN_IMAGE_SIZE = {"shortest_edge": 4 * 28**2, "longest_edge": 512 * 28**2}
QWEN_MAX_NEW_TOKENS = 256


class QwenImageModel:
    def __init__(self, source=QWEN_MODEL, device="cpu", local_files_only=False):
        self.generator = QwenChartExtractor(source, device, local_files_only, QWEN_MAX_NEW_TOKENS)

    def read_raw(self, paths):
        images = [read_rgb(path) for path in paths]
        content = [{"type": "text", "text": GEMMA_PROMPT}]
        for index, image in enumerate(images):
            content.extend([
                {"type": "text", "text": candidate_id(index)},
                {"type": "image", "image": image},
            ])
        return self.generator.generate_reply(content, images, image_size=QWEN_IMAGE_SIZE)
