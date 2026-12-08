"""Deterministic weather-fact evaluation from hash-bound generation records."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
from pathlib import Path


TEMPERATURE_TOLERANCE_C = 0.2


def weather_facts(payload):
    dates, values = payload.get("dates"), payload.get("temperatures_c")
    if (not isinstance(dates, list) or not isinstance(values, list)
            or not dates or len(dates) != len(values)):
        raise ValueError("Expected matching nonempty date and temperature lists")
    try:
        dates = [date.fromisoformat(day).isoformat() for day in dates]
    except (ValueError, TypeError) as exc:
        raise ValueError("Expected valid ISO weather dates") from exc
    if len(set(dates)) != len(dates):
        raise ValueError("Weather dates must be unique")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) for value in values):
        raise ValueError("Weather temperatures must be finite numbers")
    if str(payload.get("unit", "")).strip().lower() not in {"c", "°c", "celsius"}:
        raise ValueError("Weather facts must use Celsius")
    pairs = sorted(zip(dates, values))
    return {"dates": [day for day, _ in pairs],
            "temperatures_c": [float(value) for _, value in pairs], "unit": "C"}


def compare_weather_facts(actual, reference):
    actual, reference = weather_facts(actual), weather_facts(reference)
    result = {"correct": False, "evaluation_status": "date_mismatch",
              "comparison_error": None, "temperature_tolerance_c": TEMPERATURE_TOLERANCE_C,
              "absolute_errors_c": None, "max_absolute_error_c": None}
    if actual["dates"] != reference["dates"]:
        result["comparison_error"] = "Candidate dates do not exactly match the complete reference date grid"
        return result
    errors = [abs(Decimal(str(value)) - Decimal(str(expected)))
              for value, expected in zip(actual["temperatures_c"], reference["temperatures_c"])]
    correct = all(error <= Decimal(str(TEMPERATURE_TOLERANCE_C)) for error in errors)
    result.update(correct=correct, evaluation_status="passed" if correct else "temperature_mismatch",
                  absolute_errors_c=[float(error) for error in errors], max_absolute_error_c=float(max(errors)))
    return result


class GroundTruthImageScorer:
    def __init__(self, ground_truth, digests):
        self.ground_truth, self.digests = ground_truth, digests

    def compare(self, selected, reference):
        key = (reference["batch_index"], reference["object"], str(Path(selected).resolve()))
        record = self.ground_truth.get(key)
        if record is None:
            raise ValueError(f"Selected image has no generation record for this task: {selected}")
        if self.digests(Path(selected)) != record["image_sha256"]:
            raise ValueError(f"Selected image changed after dataset validation: {selected}")
        scores = compare_weather_facts(record["facts"], reference)
        return dict(scores, selected_dates=record["facts"]["dates"],
                    selected_temperatures_c=record["facts"]["temperatures_c"], selected_unit="C",
                    selected_image_sha256=record["image_sha256"],
                    ground_truth_source=record["source"], ground_truth_record=record["record_path"])
