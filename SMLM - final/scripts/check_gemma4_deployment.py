"""Check the existing server environment and run one offline Gemma 4 image test."""

import argparse
from datetime import date, timedelta
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


ATTENTION_IMPLEMENTATIONS = {
    "": "sdpa",
    "text_config": "sdpa",
    "vision_config": "sdpa",
    "audio_config": "eager",
}


PROMPT = (
    "Read every date and its plotted temperature from this weather chart. "
    'Return ONLY one JSON object with keys "dates" (ISO YYYY-MM-DD strings), '
    '"temperatures_c" (numbers), and "unit" ("C"). '
    "Keep every visible day, including the first and last. Preserve decimal values. "
    "Read the numeric annotations beside each plotted marker exactly, including minus signs "
    "and decimal digits. Match each annotation to its x-axis date. "
    "When the y-axis zero-degree line is visible, cross-check each temperature's sign "
    "against its marker's position relative to that line. "
    "A marker below that line has a negative temperature, including values between -1 and 0. "
    "A marker above that line has a positive temperature. "
    "Pay particular attention to minus signs that overlap a line segment or marker. "
    "Use the y-axis scale when a point has no numeric annotation. "
    "Check every date-value pair against the image before returning the JSON. "
    "Do not invent missing values. "
    'If the image cannot be read reliably, return {"error":"unreadable"}.'
)


def parse_chart(text, expected_temperatures=None):
    first, last = text.find("{"), text.rfind("}")
    if first < 0 or last < first:
        raise ValueError("Model returned no JSON object")
    result = json.loads(text[first : last + 1])
    if "error" in result:
        raise ValueError(f"Model reported: {result['error']}")
    dates = result.get("dates")
    temperatures = result.get("temperatures_c")
    if not isinstance(dates, list) or not isinstance(temperatures, list):
        raise ValueError("dates and temperatures_c must be lists")
    if not dates or len(dates) != len(temperatures):
        raise ValueError("Date and temperature counts do not match")
    if any(
        not isinstance(value, str) or date.fromisoformat(value).isoformat() != value
        for value in dates
    ):
        raise ValueError("Invalid ISO dates")
    if len(set(dates)) != len(dates):
        raise ValueError("Duplicate dates")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in temperatures
    ):
        raise ValueError("Invalid temperatures")
    if result.get("unit") != "C":
        raise ValueError("Expected temperatures in Celsius")
    if expected_temperatures is not None:
        if len(expected_temperatures) != len(temperatures):
            raise ValueError("Expected and extracted temperature counts do not match")
        mismatches = [
            f"{day} expected {expected:g}, read {actual:g}"
            for day, expected, actual in zip(dates, expected_temperatures, temperatures)
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
        ]
        if mismatches:
            raise ValueError("Temperature verification failed: " + ", ".join(mismatches))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--detail-crops",
        action="store_true",
        help="Read the full chart together with overlapping left and right detail crops",
    )
    parser.add_argument(
        "--soft-tokens", type=int, choices=(70, 140, 280, 560, 1120), default=560
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--expected-start", type=date.fromisoformat)
    parser.add_argument("--expected-days", type=int, default=8)
    parser.add_argument(
        "--expected-temperatures",
        nargs="+",
        type=float,
        help="Audit the generated temperatures against these values after inference",
    )
    parser.add_argument("--output", type=Path, default=Path("gemma4_smoke_result.json"))
    args = parser.parse_args()
    if not args.check_only and args.image is None:
        parser.error("--image is required for the image test")
    if args.expected_days < 1 or args.max_new_tokens < 1:
        parser.error("Expected days and maximum output tokens must be positive")
    if args.expected_temperatures is not None:
        if not all(math.isfinite(value) for value in args.expected_temperatures):
            parser.error("Expected temperatures must be finite numbers")
        if args.expected_start and len(args.expected_temperatures) != args.expected_days:
            parser.error("Expected temperature count must match --expected-days")

    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "numpy")
    }
    print(f"Python: {sys.executable}", flush=True)
    print(json.dumps(versions, indent=2), flush=True)
    expected = {"torch": "2.9.0+cu128", "transformers": "5.22.2", "numpy": "1.26.4"}
    if versions != expected:
        raise RuntimeError(
            f"Environment differs from the requested versions. Expected {expected}"
        )

    import torch
    import torch.nn.functional as functional
    from PIL import Image
    from transformers import AutoProcessor, Gemma4Config, Gemma4ForConditionalGeneration

    model_path = args.model.resolve()
    config = Gemma4Config.from_pretrained(model_path, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    print(
        f"Native Gemma4 classes and processor OK, config {config.model_type}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("--device must specify a CUDA device")
    torch.cuda.set_device(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(
        f"CUDA: {torch.version.cuda}, "
        f"free {free_bytes / 2**30:.2f} / {total_bytes / 2**30:.2f} GiB",
        flush=True,
    )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU must support BF16 for this deployment test")
    if args.check_only:
        print("ENVIRONMENT CHECK PASSED", flush=True)
        return

    print("Loading local BF16 weights, text/vision SDPA, audio eager ...", flush=True)
    started = time.perf_counter()
    model = Gemma4ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": str(device)},
        attn_implementation=ATTENTION_IMPLEMENTATIONS,
    ).eval()
    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - started
    print(f"Model loaded in {load_seconds:.2f} s", flush=True)

    with Image.open(args.image) as original:
        image = original.convert("RGB")
    images = [image]
    crop_boxes = []
    chart_prompt = PROMPT
    if args.detail_crops:
        width, height = image.size
        crop_boxes = [
            (0, 0, max(1, round(width * 0.7)), height),
            (min(width - 1, round(width * 0.3)), 0, width, height),
        ]
        images.extend(image.crop(box) for box in crop_boxes)
        chart_prompt += (
            " The first image is the full chart. The second image is its left 70 percent "
            "and the third image is its right 70 percent. These overlapping detail views "
            "show the same chart. Inspect numeric annotations in the detail views and "
            "match their dates and y-axis positions using the full chart. "
            "Return one combined series, with each date appearing once."
        )
    content = [{"type": "image", "image": view} for view in images]
    content.append({"type": "text", "text": chart_prompt})
    messages = [
        {
            "role": "user",
            "content": content,
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
        processor_kwargs={"images_kwargs": {"max_soft_tokens": args.soft_tokens}},
    ).to(device, dtype=torch.bfloat16)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs, do_sample=False, max_new_tokens=args.max_new_tokens
        )
    torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - started
    new_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    reply = processor.decode(new_ids, skip_special_tokens=True)
    print("\nMODEL REPLY\n" + reply, flush=True)

    started = time.perf_counter()
    with torch.inference_mode():
        features = model.get_image_features(
            pixel_values=inputs["pixel_values"][:1],
            image_position_ids=inputs["image_position_ids"][:1],
            return_dict=True,
        )
        # Pool valid visual tokens from the original full image, then normalize.
        image_tokens = features.pooler_output[0]
        image_vector = functional.normalize(image_tokens.float().mean(dim=0), dim=0)
    torch.cuda.synchronize(device)
    feature_seconds = time.perf_counter() - started
    if image_vector.ndim != 1 or not torch.isfinite(image_vector).all().item():
        raise RuntimeError("Invalid image feature vector")
    vector_norm = image_vector.norm().item()
    if not math.isclose(vector_norm, 1.0, abs_tol=1e-4):
        raise RuntimeError("Image feature vector is not normalized")

    result = {
        "model": str(model_path),
        "image": str(args.image.resolve()),
        "versions": versions,
        "prompt": chart_prompt,
        "soft_tokens": args.soft_tokens,
        "detail_crops": args.detail_crops,
        "detail_crop_boxes": crop_boxes,
        "input_image_count": len(images),
        "thinking": False,
        "attention_implementation": ATTENTION_IMPLEMENTATIONS,
        "raw_reply": reply,
        "expected_temperatures_c": args.expected_temperatures,
        "generated_tokens": new_ids.numel(),
        "load_seconds": load_seconds,
        "generation_seconds": generation_seconds,
        "feature_seconds": feature_seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "visual_pooling": "mean_valid_projected_tokens_l2",
        "visual_vector_dimension": image_vector.numel(),
        "visual_vector_norm": vector_norm,
        "status": "pending_validation",
    }
    try:
        result["chart"] = parse_chart(reply, args.expected_temperatures)
        if args.expected_start:
            expected_dates = [
                (args.expected_start + timedelta(days=index)).isoformat()
                for index in range(args.expected_days)
            ]
            if result["chart"]["dates"] != expected_dates:
                raise ValueError(f"Expected date coverage {expected_dates}")
        result["status"] = "ok"
    except (ValueError, TypeError) as error:
        result["status"] = "chart_validation_failed"
        result["error"] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nResult: {args.output.resolve()}", flush=True)
    print(
        f"Generation {generation_seconds:.2f} s, visual features {feature_seconds:.2f} s",
        flush=True,
    )
    print(
        f"Peak allocated {result['peak_allocated_gib']:.2f} GiB, "
        f"vector dimension {image_vector.numel()}",
        flush=True,
    )
    if result["status"] != "ok":
        raise RuntimeError(result["error"])
    print("IMAGE DEPLOYMENT TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
