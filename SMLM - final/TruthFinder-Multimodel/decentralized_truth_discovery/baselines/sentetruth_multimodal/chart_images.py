"""CLIP and PP-Chart2Table aggregation driven by chart-image content."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import warnings

import numpy as np
import pandas as pd

from .chart_tables import ChartDataError, ChartTable, align_chart_tables, compare_aligned, parse_chart_table
from ...core.multimodal_data import IMAGE_COLUMNS
from ..multimodal_support import support_matrix


DEFAULT_CHART_MODEL = "PaddlePaddle/PP-Chart2Table_safetensors"


def _model_source(model, default_model, folder):
    """Use a downloaded sibling model directory when the default is requested."""
    local = Path(__file__).resolve().parents[4] / "image-models" / folder
    if str(model) == default_model and (local / "config.json").is_file():
        return str(local)
    return str(model)


@dataclass
class ChartFeatures:
    vector: np.ndarray
    times: np.ndarray
    values: np.ndarray
    table: str = ""
    data: ChartTable | None = None


class ClipChartTableExtractor:
    def __init__(self, clip_model="openai/clip-vit-base-patch32", chart_model=None,
                 device=None, local_files_only=False, max_patches=None, *, deplot_model=None):
        if chart_model is not None and deplot_model is not None:
            raise ValueError("Specify chart_model only once.")
        if max_patches is not None:
            if isinstance(max_patches, bool) or not isinstance(max_patches, int) or max_patches <= 0:
                raise ValueError("max_patches must be a positive integer.")
            warnings.warn("PP-Chart2Table uses its own image processor. max_patches is ignored.",
                          DeprecationWarning, stacklevel=2)
        self.clip_model_name = _model_source(clip_model, "openai/clip-vit-base-patch32", "clip-vit-base-patch32")
        self.chart_model_name = _model_source(chart_model or deplot_model or DEFAULT_CHART_MODEL,
                                             DEFAULT_CHART_MODEL, "PP-Chart2Table_safetensors")
        self.device = device
        self.local_files_only = local_files_only
        self._clip = None
        self._chart = None
        self.inference = None

    def _load(self):
        if self._clip is not None and self._chart is not None:
            return
        import torch
        try:
            from transformers import AutoProcessor, CLIPModel, AutoModelForImageTextToText, PPChart2TableProcessor
        except ImportError as exc:
            raise RuntimeError("PP-Chart2Table requires the dependencies in requirements-images.txt (Transformers >= 5.4).") from exc

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"local_files_only": self.local_files_only}
        clip_processor = AutoProcessor.from_pretrained(self.clip_model_name, **kwargs)
        clip = CLIPModel.from_pretrained(self.clip_model_name, **kwargs).to(device).eval()
        # Preserve the model's bundled Qwen2 tokenizer pattern.
        chart_processor = PPChart2TableProcessor.from_pretrained(
            self.chart_model_name, fix_mistral_regex=False, **kwargs,
        )
        chart = AutoModelForImageTextToText.from_pretrained(
            self.chart_model_name, dtype=torch.float32, **kwargs,
        ).to(device).eval()
        self.device = device
        self._clip_processor, self._clip = clip_processor, clip
        self._chart_processor, self._chart = chart_processor, chart

    def extract(self, path, **_legacy_context) -> ChartFeatures:
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
        except (OSError, UnidentifiedImageError) as exc:
            raise ChartDataError(f"Cannot read image: {exc}") from exc
        vector, table = (self.inference or self.infer)(rgb)
        # PP-Chart2Table emits pipe-separated rows, accepted by the existing parser.
        data = parse_chart_table(table)
        values = data.values[:, 0] if data.values.shape[1] == 1 else data.values
        return ChartFeatures(vector, data.coordinates, values, table, data)

    def infer(self, rgb):
        import torch

        self._load()
        with torch.inference_mode():
            clip_inputs = self._clip_processor(images=rgb, return_tensors="pt").to(self.device)
            clip_features = self._clip.get_image_features(**clip_inputs)
            # Transformers 5 returns the projected features in pooler_output.
            vector = getattr(clip_features, "pooler_output", clip_features)[0].detach().float().cpu().numpy()
            plot_inputs = self._chart_processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": rgb}]}],
                tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            ).to(self.device)
            tokens = self._chart.generate(**plot_inputs, max_new_tokens=2048, do_sample=False)
            # The decoder-only model returns the input prompt before its table.
            generated = tokens[:, plot_inputs["input_ids"].shape[1]:]
            table = self._chart_processor.batch_decode(
                generated, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0].strip()
        return vector, table


# Keep imports in existing callers working after the model replacement.
ClipDeplotExtractor = ClipChartTableExtractor


class ChartImageAggregator:
    feature_error = ChartDataError

    def __init__(self, *, extractor=None, base_dir=None, grid_points=32,
                 numeric_scale=None, trend_scale=None, weights=(0.1, 0.5, 0.4),
                 clip_model="openai/clip-vit-base-patch32", deplot_model=None,
                 device=None, local_files_only=False, chart_model=None):
        if int(grid_points) != grid_points or grid_points < 2:
            raise ValueError("image_grid_points must be an integer >= 2.")
        if numeric_scale is not None or trend_scale is not None:
            warnings.warn("Image scale floors are deprecated and ignored.", FutureWarning, stacklevel=2)
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
            raise ValueError("Image weights must be three nonnegative values summing to 1.")
        self.extractor = extractor if extractor is not None else ClipChartTableExtractor(
            clip_model, chart_model, device, local_files_only, deplot_model=deplot_model,
        )
        self.base_dir = Path(base_dir or ".").resolve()
        self.grid_points = int(grid_points)
        self.weights = weights

    @staticmethod
    def normalize_frame(frame):
        if frame is None or frame.empty:
            return pd.DataFrame(columns=IMAGE_COLUMNS)
        out = frame.copy().reset_index(drop=True)
        for key in ("website", "object", "fact"):
            if key not in out or out[key].isna().any():
                raise ValueError(f"Image reports require nonmissing {key} values.")
            out[key] = out[key].astype(str)
        if "batch_index" not in out:
            out["batch_index"] = 0
        if out.duplicated(["website", "object"]).any():
            raise ValueError("Only one image per source and object is allowed in a batch.")
        for column in IMAGE_COLUMNS:
            if column not in out:
                out[column] = None
        return out[IMAGE_COLUMNS]

    @staticmethod
    def _table(features):
        if features.data is not None:
            data = features.data
        elif "|" in features.table:
            data = parse_chart_table(features.table)
        else:
            coordinates = np.asarray(features.times, dtype=float)
            values = np.asarray(features.values, dtype=float)
            if coordinates.ndim != 1 or values.ndim not in (1, 2):
                raise ChartDataError("Invalid extracted chart arrays.")
            values = values[:, None] if values.ndim == 1 else values
            count = values.shape[1] if values.ndim == 2 else 0
            data = ChartTable("numeric", tuple(map(str, coordinates)), coordinates,
                              tuple(f"series-{i}" for i in range(count)), ("",) * count,
                              values, np.zeros(count))
        if data.values.ndim != 2 or data.values.shape != (len(data.labels), len(data.series)):
            raise ChartDataError("Invalid extracted chart matrix.")
        if data.coordinates.shape != (len(data.labels),) or not np.isfinite(data.coordinates).all():
            raise ChartDataError("Invalid extracted axis coordinates.")
        if not np.isfinite(data.values).any() or np.isinf(data.values).any():
            raise ChartDataError("Chart matrix requires finite numeric evidence.")
        if data.axis_kind != "categorical" and (np.diff(data.coordinates) <= 0).any():
            raise ChartDataError("Extracted ordered coordinates must increase strictly.")
        if len(data.units) != len(data.series) or data.resolutions.shape != (len(data.series),):
            raise ChartDataError("Invalid extracted series metadata.")
        if not np.isfinite(data.resolutions).all() or (data.resolutions < 0).any():
            raise ChartDataError("Invalid extracted display precision.")
        return data

    def _mix(self, visual, numeric, structure):
        available = np.array([True, True, structure is not None])
        weights = self.weights * available
        components = np.array([visual, numeric, structure if structure is not None else 0.0])
        return float(weights @ components / weights.sum()) if weights.sum() > 0 else 0.0

    def build_affinities(self, frame, reliabilities, weighted_median: Callable):
        for object_id, candidates, pairs, errors in self.build_pairwise(frame, reliabilities, weighted_median):
            yield object_id, candidates, support_matrix(len(candidates), pairs, self._mix), errors

    def extract_candidate(self, path):
        if not path.is_file():
            raise ChartDataError(f"Image file does not exist: {path}")
        features = self.extractor.extract(path)
        vector = np.asarray(features.vector, dtype=float)
        norm = np.linalg.norm(vector)
        if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-12:
            raise ChartDataError("Invalid image embedding.")
        return vector / (norm + 1e-8), self._table(features)

    def build_pairwise(self, frame, reliabilities, weighted_median: Callable):
        frame = self.normalize_frame(frame)
        for object_id, group in frame.groupby("object", sort=True):
            candidates, extracted, errors = [], [], []
            for row in group.sort_values(["website", "fact"], kind="stable").itertuples():
                try:
                    path = Path(row.fact)
                    path = (path if path.is_absolute() else self.base_dir / path).resolve()
                    extracted.append(self.extract_candidate(path))
                except ChartDataError as exc:
                    errors.append({"agent": row.website, "error": str(exc)})
                    continue
                candidates.append((row.website, str(path)))
            pairs = self.compare_features([source for source, _ in candidates], extracted, reliabilities, weighted_median)
            yield str(object_id), candidates, pairs, errors

    def compare_features(self, sources, extracted, reliabilities, weighted_median: Callable):
        count = len(sources)
        if count < 2:
            return []

        weights = np.array([reliabilities[source] for source in sources], dtype=float)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("SenteTruth requires finite, nonnegative source reputations.")
        vectors, tables = zip(*extracted)
        aligned = align_chart_tables(tables, weights, weighted_median, self.grid_points)
        vectors = np.stack(vectors)
        visual = np.clip(vectors @ vectors.T, 0.0, 1.0)
        pairs = []
        for i in range(count):
            for j in range(i + 1, count):
                numeric, structure, _ = compare_aligned(
                    aligned.values[i], aligned.values[j], aligned.groups,
                    scales=aligned.scales, trend_scales=aligned.trend_scales,
                )
                pairs.append((i, j, (visual[i, j], numeric, structure)))
        return pairs
