"""Run shared-reputation numeric/text/image/audio/video aggregation on agent JSON reports.

python -m decentralized_truth_discovery.examples.multimodal_replay \
    --input dataset.json --output results.json
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time

from decentralized_truth_discovery.core import SemanticTruthFinder, load_multimodal_dataset
from decentralized_truth_discovery.core.chart_images import ChartDataError, ClipChartTableExtractor, DEFAULT_CHART_MODEL


class ReplayProgress:
    """Report image attempts and batch saves while forwarding extraction calls."""

    def __init__(self, extractor, total_batches, total_images):
        self.extractor = extractor
        self.total_batches = total_batches
        self.total_images = total_images
        self.completed_images = 0
        self.completed_batches = 0
        self.batch_position = 0
        self.batch_index = None
        self.batch_start_images = 0
        self.started = time.monotonic()

    def report(self, stage):
        elapsed = time.monotonic() - self.started
        completed = self.completed_images if self.total_images else self.completed_batches
        total = self.total_images if self.total_images else self.total_batches
        eta = "estimating"
        if completed:
            remaining = elapsed / completed * max(0, total - completed)
            eta = str(timedelta(seconds=int(remaining)))
        print(
            f"Batch {self.batch_position}/{self.total_batches} (index={self.batch_index}) | "
            f"images {self.completed_images}/{self.total_images} | ETA ~{eta} | {stage}",
            flush=True,
        )

    def start_batch(self, position, batch_index):
        self.batch_position = position
        self.batch_index = batch_index
        self.batch_start_images = self.completed_images
        self.report("starting batch")

    def extract(self, path):
        self.report(f"reading {Path(path).parent.name}/{Path(path).name}")
        status = "failed"
        try:
            features = self.extractor.extract(path)
            status = "ok"
            return features
        except ChartDataError:
            status = "invalid"
            raise
        finally:
            self.completed_images += 1
            self.report(f"image extraction {status}")

    def finish_batch(self, image_count, *, saved):
        # Missing files are handled by the aggregator before calling extract.
        self.completed_images = self.batch_start_images + image_count
        self.completed_batches += 1
        self.report("batch saved" if saved else "batch complete")


def write_result(result, output_path):
    """Atomically publish a JSON snapshot containing complete batches."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output_path.parent, suffix=".json.tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_dataset(input_path, *, finder=None, output_path=None, show_progress=False):
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve() if output_path is not None else None
    if input_path == output_path:
        raise ValueError("Input dataset and output result must have different paths.")
    inputs = load_multimodal_dataset(input_path)
    finder = finder if finder is not None else SemanticTruthFinder(enable_zk_proof=False)
    extractor = finder._image_aggregator.extractor
    progress = ReplayProgress(extractor, len(inputs), sum(len(frames[2]) for frames in inputs)) if show_progress else None
    result = {
        "job": {"batches": []},
        "source_reliability": finder.get_reliability(),
        "chart_model": getattr(extractor, "chart_model_name", None),
        "run_status": "running" if inputs else "complete",
        "completed_batches": 0,
        "total_batches": len(inputs),
    }
    if progress is not None:
        finder._image_aggregator.extractor = progress
    try:
        for position, frames in enumerate(inputs, 1):
            numeric, _, images = frames[:3]
            batch_index = numeric.attrs["batch_index"]
            if progress is not None:
                progress.start_batch(position, batch_index)
            numeric_out, text_out, image_out, *media_outputs = finder.process_batch(*frames)
            batch_result = {
                "batchIndex": batch_index,
                "numeric": json.loads(numeric_out.to_json(orient="records", force_ascii=False)),
                "text": json.loads(text_out.to_json(orient="records", force_ascii=False)),
                "image": json.loads(image_out.to_json(orient="records", force_ascii=False)),
                "source_reliability": finder.get_reliability(),
            }
            media_names = (name for name, frame in zip(("audio", "video"), frames[3:]) if frame is not None)
            for name, output in zip(media_names, media_outputs):
                batch_result[name] = json.loads(output.to_json(orient="records", force_ascii=False))
            result["job"]["batches"].append(batch_result)
            result["source_reliability"] = finder.get_reliability()
            result["completed_batches"] = position
            result["run_status"] = "complete" if position == len(inputs) else "running"
            if output_path is not None:
                write_result(result, output_path)
            if progress is not None:
                progress.finish_batch(len(images), saved=output_path is not None)
        if output_path is not None and not inputs:
            write_result(result, output_path)
    finally:
        finder._image_aggregator.extractor = extractor
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-files-only", action="store_true", help="Load pretrained models from local caches only.")
    parser.add_argument("--tfidf", action="store_true", help="Use the existing TF-IDF text encoder.")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--chart-model", "--deplot-model", dest="chart_model", default=DEFAULT_CHART_MODEL,
                        help="PP-Chart2Table model ID or local directory. --deplot-model is a legacy alias.")
    parser.add_argument("--device", default=None, help="Media inference device, e.g. cpu or cuda.")
    parser.add_argument("--beats-checkpoint", type=Path, help="Local pretrained BEATs iter3+ AS2M .pt file.")
    parser.add_argument("--ffmpeg", help="FFmpeg executable for MP4 decoding.")
    parser.add_argument("--max-patches", type=int, default=None,
                        help="Legacy DePlot option, ignored by PP-Chart2Table.")
    parser.add_argument("--grid-points", type=int, default=32, help="Maximum ordered-axis samples contributed by each chart.")
    parser.add_argument("--numeric-scale", type=float, help="Deprecated image numeric scale floor, ignored.")
    parser.add_argument("--trend-scale", "--structural-scale", dest="trend_scale", type=float,
                        help="Deprecated image trend scale floor, ignored.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input dataset and output result must have different paths.")
    if args.max_patches is not None and args.max_patches <= 0:
        parser.error("--max-patches must be a positive integer.")
    if args.max_patches is not None:
        print("PP-Chart2Table uses its own image processor. --max-patches is ignored.", flush=True)
    print(f"Preparing replay | PP-Chart2Table model={args.chart_model} | ETA initializing", flush=True)
    finder = SemanticTruthFinder(
        use_sbert=not args.tfidf, enable_zk_proof=False, local_files_only=args.local_files_only,
        clip_model=args.clip_model, chart_model=args.chart_model, image_device=args.device,
        beats_checkpoint=args.beats_checkpoint, audio_device=args.device, video_ffmpeg=args.ffmpeg,
        image_grid_points=args.grid_points,
        image_numeric_scale=args.numeric_scale, image_trend_scale=args.trend_scale,
        image_extractor=ClipChartTableExtractor(
            clip_model=args.clip_model, chart_model=args.chart_model,
            device=args.device, local_files_only=args.local_files_only,
        ),
    )
    result = run_dataset(args.input, finder=finder, output_path=args.output, show_progress=True)
    print(f"Saved {len(result['job']['batches'])} batches to {args.output.resolve()}")


if __name__ == "__main__":
    main()
