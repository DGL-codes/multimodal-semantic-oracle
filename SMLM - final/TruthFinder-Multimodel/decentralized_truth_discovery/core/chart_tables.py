"""Parse and compare chart tables using evidence extracted from the images."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta, timezone
from decimal import Decimal
import re
import unicodedata
from typing import Callable

import numpy as np
import pandas as pd


class ChartDataError(ValueError):
    """The extracted chart table cannot provide usable evidence."""


@dataclass
class ChartTable:
    axis_kind: str
    labels: tuple[str, ...]
    coordinates: np.ndarray
    series: tuple[str, ...]
    units: tuple[str, ...]
    values: np.ndarray
    resolutions: np.ndarray
    axis_unit: str = ""
    title: str = ""


@dataclass
class AlignedCharts:
    values: np.ndarray
    scales: np.ndarray
    columns: list[dict]
    groups: list[tuple[np.ndarray, bool]]
    scale_info: list[dict]
    trend_scales: np.ndarray


def _label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().strip('"').split()).casefold()


def _unit_spec(label: str) -> tuple[str, float, float]:
    text = _label(label).replace(" ", "")
    conversions = {
        "°c": ("C", 1.0, 0.0), "c": ("C", 1.0, 0.0), "celsius": ("C", 1.0, 0.0),
        "摄氏度": ("C", 1.0, 0.0), "摄氏": ("C", 1.0, 0.0),
        "°f": ("C", 5 / 9, -32 * 5 / 9), "f": ("C", 5 / 9, -32 * 5 / 9),
        "fahrenheit": ("C", 5 / 9, -32 * 5 / 9), "华氏度": ("C", 5 / 9, -32 * 5 / 9),
        "k": ("C", 1.0, -273.15), "kelvin": ("C", 1.0, -273.15),
        "%": ("ratio", .01, 0.0), "percent": ("ratio", .01, 0.0), "percentage": ("ratio", .01, 0.0),
        "mm": ("m", .001, 0.0), "cm": ("m", .01, 0.0), "m": ("m", 1.0, 0.0),
        "km": ("m", 1000.0, 0.0), "米": ("m", 1.0, 0.0), "公里": ("m", 1000.0, 0.0),
        "毫米": ("m", .001, 0.0), "厘米": ("m", .01, 0.0), "千米": ("m", 1000.0, 0.0),
        "mg": ("kg", .000001, 0.0), "g": ("kg", .001, 0.0), "kg": ("kg", 1.0, 0.0),
        "毫克": ("kg", .000001, 0.0), "克": ("kg", .001, 0.0), "千克": ("kg", 1.0, 0.0), "公斤": ("kg", 1.0, 0.0),
        "s": ("s", 1.0, 0.0), "seconds": ("s", 1.0, 0.0), "秒": ("s", 1.0, 0.0),
        "min": ("s", 60.0, 0.0), "minutes": ("s", 60.0, 0.0), "分钟": ("s", 60.0, 0.0),
        "h": ("s", 3600.0, 0.0), "hours": ("s", 3600.0, 0.0), "小时": ("s", 3600.0, 0.0),
    }
    if text in conversions:
        return conversions[text]
    currencies = {"$": "$", "usd": "USD", "us$": "USD", "美元": "USD", "eur": "EUR", "€": "EUR",
                  "cny": "CNY", "rmb": "CNY", "人民币": "CNY", "元": "元", "¥": "¥", "￥": "¥",
                  "gbp": "GBP", "£": "£", "jpy": "JPY", "usdt": "USDT", "usdc": "USDC"}
    multiplier = 1.0
    scales = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "百万": 1e6, "亿": 1e8, "万": 1e4, "千": 1e3}
    for token, factor in scales.items():
        if token in text:
            text = text.replace(token, "")
            multiplier *= factor
    return currencies.get(text, text), multiplier, 0.0


def _header(header: str) -> tuple[str, tuple[str, float, float]]:
    text = unicodedata.normalize("NFKC", header).strip()
    match = re.search(r"\(([^()]*)\)\s*$|\[([^\[\]]*)\]\s*$", text)
    if match:
        name = text[:match.start()].strip()
        unit_text = (match[1] or match[2] or "").strip()
        if not unit_text:
            return _label(name), ("", 1.0, 0.0)
        if re.fullmatch(r"\d{4}", unit_text):
            return _label(text), ("", 1.0, 0.0)
        magnitude = {"k": 1e3, "M": 1e6, "B": 1e9}.get(unit_text)
        if magnitude is not None:
            currency = re.search(r"\b(USD|EUR|CNY|GBP|JPY|USDT|USDC)\s*$", name, re.I)
            unit = currency[1].upper() if currency else ""
            name = name[:currency.start()].strip() if currency else name
            return _label(name), (unit, magnitude, 0.0)
        spec = _unit_spec(unit_text)
        canonical_units = {"C", "m", "kg", "s", "ratio", "USD", "EUR", "CNY", "GBP", "JPY", "USDT", "USDC"}
        series_name = name if spec[0] in canonical_units or spec[1:] != (1.0, 0.0) else text
        return _label(series_name), spec
    match = re.search(r"\s+(°[CF]|[℃℉%]|USD|EUR|CNY|GBP|JPY)\s*$", text, re.I)
    if match:
        return _label(text[:match.start()]), _unit_spec(match[1])
    if text.upper() in {"USD", "EUR", "CNY", "GBP", "JPY", "USDT", "USDC"} or text == "%":
        return _label(text), _unit_spec(text)
    return _label(text), ("", 1.0, 0.0)


def _number(cell: str, default_unit: tuple[str, float, float]) -> tuple[float, str, float]:
    text = unicodedata.normalize("NFKC", cell).strip().replace(",", "").replace("−", "-")
    text = re.sub(r"(?<=\d)\s(?=\d{3}(?:\D|$))", "", text)
    if _label(text) in {"", "-", "—", "n/a", "na", "nan", "null"}:
        return np.nan, default_unit[0], 0.0
    match = re.fullmatch(r"([^\d+\-.]*)([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(.*)", text)
    if not match:
        raise ChartDataError(f"Unrecognized chart value: {cell!r}")
    prefix, number, suffix = (part.strip() for part in match.groups())
    unit, factor, offset = default_unit
    symbol_units = {"$": {"USD", "USDT", "USDC"}, "¥": {"CNY", "JPY"}, "£": {"GBP"}}
    if prefix or suffix:
        magnitude = {"k": 1e3, "m": 1e6, "b": 1e9}.get(suffix.casefold())
        physical_suffix = suffix == default_unit[0] or (suffix == "K" and default_unit[0] == "C")
        if magnitude is not None and not physical_suffix:
            unit = default_unit[0] if default_unit[0] in symbol_units.get(prefix, set()) else (_unit_spec(prefix)[0] or unit)
            factor, offset = magnitude, 0.0
        else:
            unit, factor, offset = _unit_spec(prefix + suffix)
            unit = unit or default_unit[0]
            if not suffix and default_unit[0] in symbol_units.get(prefix, set()):
                unit, factor, offset = default_unit
    try:
        value = float(number) * factor + offset
        resolution = 10.0 ** Decimal(number).as_tuple().exponent * abs(factor)
    except (ValueError, OverflowError) as exc:
        raise ChartDataError(f"Invalid extracted number {number!r}") from exc
    if not np.isfinite(value) or not np.isfinite(resolution):
        raise ChartDataError("Chart values and display precision must be finite.")
    return value, unit, float(resolution)


def _image_timezone(text: str):
    match = re.search(r"\b(?:UTC|GMT)\s*([+-])(\d{1,2})(?::?(\d{2}))?\b", text, re.I)
    if match:
        hours, remainder = int(match[2]), int(match[3] or 0)
        if hours > 23 or remainder > 59:
            raise ChartDataError("Invalid timezone offset extracted from the chart.")
        minutes = hours * 60 + remainder
        return timezone(timedelta(minutes=minutes if match[1] == "+" else -minutes))
    match = re.search(r"\b[A-Za-z_]+/[A-Za-z_]+\b", text)
    if match:
        try:
            return pd.Timestamp("2000-01-01").tz_localize(match[0]).tzinfo
        except (ValueError, KeyError):
            pass
    return timezone.utc if re.search(r"\b(?:UTC|GMT)\b", text, re.I) else None


def _axis(labels: list[str], header: str, title: str) -> tuple[str, tuple[str, ...], np.ndarray, str]:
    timezone_info = _image_timezone(header) or _image_timezone(title)
    labels = [re.sub(r"^(\d{1,2})月(\d{1,2})日$", r"\1-\2", label) for label in labels]
    full_dates = all(re.match(r"\d{4}[-/年]\d{1,2}", label) for label in labels)
    years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", header + " " + title))
    short_dates = all(re.fullmatch(r"\d{1,2}[-/]\d{1,2}", label) for label in labels)
    if full_dates or (short_dates and len(years) == 1):
        date_only = short_dates or all(
            re.fullmatch(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?", label) for label in labels
        )
        stamps = []
        for label in labels:
            value = label.replace("年", "-").replace("月", "-").replace("日", "")
            value = next(iter(years)) + "-" + value if short_dates else value
            try:
                stamp = pd.Timestamp(value)
                if not date_only and stamp.tzinfo is None and timezone_info is not None:
                    stamp = stamp.tz_localize(timezone_info)
                stamps.append(stamp)
            except Exception as exc:
                raise ChartDataError(f"Invalid extracted date {label!r}") from exc
        awareness = {stamp.tzinfo is not None for stamp in stamps}
        if len(awareness) != 1:
            raise ChartDataError("A chart mixes dates with incompatible timezone information.")
        aware = awareness.pop()
        normalized = [stamp.tz_convert("UTC") if aware else stamp for stamp in stamps]
        positions = [stamp.timestamp() if aware else stamp.tz_localize("UTC").timestamp() for stamp in normalized]
        return "temporal", tuple(stamp.isoformat() for stamp in normalized), np.array(positions), "UTC" if aware else "calendar"
    if all(re.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?", label) for label in labels):
        positions = []
        day_offset = 0
        for label in labels:
            parts = [int(part) for part in label.split(":")]
            if parts[0] > 23 or parts[1] > 59 or (len(parts) == 3 and parts[2] > 59):
                raise ChartDataError(f"Invalid extracted clock label {label!r}")
            position = parts[0] * 3600 + parts[1] * 60 + (parts[2] if len(parts) == 3 else 0) + day_offset
            if positions and position < positions[-1] - 12 * 3600:
                day_offset += 86400
                position += 86400
            positions.append(position)
        return "temporal", tuple(labels), np.array(positions, dtype=float), "clock"
    name, unit_spec = _header(header)
    if not unit_spec[0]:
        named_unit = _unit_spec(name)
        if named_unit[0] in {"s", "m", "kg", "ratio", "C"}:
            unit_spec = named_unit
    numeric = all(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", label) for label in labels)
    if numeric and not re.search(r"category|类别|编号|\bid\b", name):
        positions = np.array([float(label) * unit_spec[1] + unit_spec[2] for label in labels])
        return "numeric", tuple(labels), positions, unit_spec[0]
    return "categorical", tuple(_label(label) for label in labels), np.arange(len(labels), dtype=float), ""


def _orient_table_rows(rows: list[list[str]], title: str) -> list[list[str]]:
    """Transpose tables with explicit evidence that series occupy rows."""
    header = rows[0][0]
    axis_name, axis_spec = _header(header)
    row_labels = [row[0] for row in rows[1:]]
    try:
        vertical_kind = _axis(row_labels, header, title)[0]
        horizontal_kind = _axis(rows[0][1:], header, title)[0]
    except ChartDataError:
        # Preserve validation errors in the original column-oriented parser.
        return rows
    if vertical_kind != "categorical":
        return rows
    row_headers = [_header(label) for label in row_labels]
    measurement_rows = all(
        unit[0] and name != _label(label)
        for label, (name, unit) in zip(row_labels, row_headers)
    )
    column_units = any(_header(label)[1][0] for label in rows[0][1:])
    axis_hint = axis_spec[0] or re.search(
        r"\b(?:x|date|time|datetime|timestamp|year)\b|横轴|日期|时间|年份", axis_name,
    )
    ordered_columns = horizontal_kind != "categorical" and bool(axis_hint)
    if ordered_columns or (measurement_rows and not column_units):
        return [list(column) for column in zip(*rows)]
    # Two unlabeled categorical directions are ambiguous. Keep the existing layout.
    return rows


def parse_chart_table(text: str) -> ChartTable:
    lines = [line.strip() for line in text.replace("<0x0A>", "\n").splitlines() if "|" in line]
    rows = [[cell.strip().strip('"') for cell in line.strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r"[:\-\s]*", cell) for cell in row)]
    titles = []
    while rows and rows[0][0].upper() in {"TITLE", "CAPTION"}:
        titles.extend(rows.pop(0)[1:])
    if len(rows) < 2 or len(rows[0]) < 2:
        raise ChartDataError("Expected an axis column, numeric series and at least one data row.")
    if any(len(row) != len(rows[0]) for row in rows[1:]):
        raise ChartDataError("Chart table rows have inconsistent column counts.")
    rows = _orient_table_rows(rows, " ".join(titles))
    headers, records = rows[0], rows[1:]
    if any(not _label(row[0]) for row in records):
        raise ChartDataError("Chart axis labels must be present.")
    series = [_header(header) for header in headers[1:]]
    if len({name for name, _ in series}) != len(series):
        raise ChartDataError("Chart series labels must be distinct.")
    values = np.full((len(records), len(series)), np.nan)
    units, resolutions = [], []
    for column, (_, unit_spec) in enumerate(series):
        observed_units, precision = set(), []
        for index, row in enumerate(records):
            value, unit, resolution = _number(row[column + 1], unit_spec)
            values[index, column] = value
            if np.isfinite(value):
                observed_units.add(unit)
                precision.append(resolution)
        if len(observed_units) > 1:
            raise ChartDataError("A chart series contains incompatible units.")
        units.append(next(iter(observed_units), unit_spec[0]))
        precision_peak = max(precision, default=0.0)
        resolutions.append(float(np.median(np.array(precision) / precision_peak) * precision_peak) if precision_peak else 0.0)
    if not np.isfinite(values).any():
        raise ChartDataError("Chart table contains no finite numeric evidence.")
    kind, labels, coordinates, axis_unit = _axis([row[0] for row in records], headers[0], " ".join(titles))
    if not np.isfinite(coordinates).all():
        raise ChartDataError("Extracted axis coordinates must be finite.")
    keep, seen = [], {}
    for index, label in enumerate(labels):
        key = label if kind == "categorical" else float(coordinates[index])
        if key in seen:
            previous = seen[key]
            both = np.isfinite(values[index]) & np.isfinite(values[previous])
            if not np.array_equal(values[index, both], values[previous, both]):
                raise ChartDataError("Conflicting values at a duplicate axis label.")
            values[previous] = np.where(np.isfinite(values[previous]), values[previous], values[index])
        else:
            seen[key] = index
            keep.append(index)
    if kind != "categorical":
        keep.sort(key=lambda index: coordinates[index])
    return ChartTable(kind, tuple(labels[index] for index in keep), coordinates[keep],
                      tuple(name for name, _ in series), tuple(units), values[keep],
                      np.array(resolutions), axis_unit, " ".join(titles))


def _interdecile_span(values: np.ndarray, *, adjacent_changes: bool = False) -> float:
    finite = np.isfinite(values)
    valid = finite[:-1] & finite[1:] if adjacent_changes else finite
    if not valid.any():
        return np.nan
    # Scale by a power of two to avoid overflow without perturbing exact differences.
    peak = float(np.max(np.abs(values[finite])))
    if peak:
        peak = float(np.ldexp(1.0, np.frexp(peak)[1] - 1))
    relative = np.where(finite, values, np.nan)
    if peak:
        relative /= peak
    evidence = np.diff(relative) if adjacent_changes else relative
    lower, upper = np.quantile(evidence[valid], (0.1, 0.9))
    return min(peak * float(upper - lower), float(np.finfo(float).max))


def align_chart_tables(tables: list[ChartTable], weights: np.ndarray, weighted_median: Callable,
                       grid_points: int) -> AlignedCharts:
    all_single = all(len(table.series) == 1 for table in tables)
    grids, unit_sets = {}, {}
    for table in tables:
        domain = (table.axis_kind, table.axis_unit)
        points = table.labels if table.axis_kind == "categorical" else table.coordinates
        if table.axis_kind != "categorical" and len(points) > grid_points:
            fractions = np.linspace(0, 1, grid_points)
            points = (1 - fractions) * points[0] + fractions * points[-1]
        grids.setdefault(domain, set()).update(points)
        for name, unit in zip(table.series, table.units):
            if unit:
                unit_sets.setdefault((domain, "value" if all_single else name), set()).add(unit)
    keys, series_info = set(), []
    for source, table in enumerate(tables):
        domain = (table.axis_kind, table.axis_unit)
        for column, (name, unit) in enumerate(zip(table.series, table.units)):
            name = "value" if all_single else name
            known_units = unit_sets.get((domain, name), set())
            unit = next(iter(known_units)) if not unit and len(known_units) == 1 else unit
            group = (domain, name, unit)
            points = sorted(grids[domain])
            keys.update((group, point) for point in points)
            series_info.append((source, column, group, points))
    keys = sorted(keys)
    lookup = {key: index for index, key in enumerate(keys)}
    values = np.full((len(tables), len(keys)), np.nan)
    summaries = {}
    for source, column, group, points in series_info:
        table = tables[source]
        observations = table.values[:, column]
        finite = np.isfinite(observations)
        if not finite.any():
            continue
        observations = observations[finite]
        if table.axis_kind == "categorical":
            observed = {label: value for label, value in zip(np.array(table.labels)[finite], observations)}
            aligned = np.array([observed.get(point, np.nan) for point in points])
        else:
            coordinates = table.coordinates[finite]
            coordinate_scale = float(np.max(np.abs(coordinates))) or 1.0
            with np.errstate(over="ignore", invalid="ignore"):
                normalized_points = np.array(points) / coordinate_scale
            aligned = np.interp(normalized_points, coordinates / coordinate_scale, observations, left=np.nan, right=np.nan)
        for point, value in zip(points, aligned):
            values[source, lookup[(group, point)]] = value
        numeric_span = _interdecile_span(aligned)
        # Categorical charts use contrasts between labels rather than ordered changes.
        trend_span = (numeric_span if table.axis_kind == "categorical"
                      else _interdecile_span(aligned, adjacent_changes=True))
        summaries.setdefault(group, []).append((numeric_span, trend_span, weights[source]))
    scales = np.ones(len(keys))
    trend_scales = np.ones(len(keys))
    groups, scale_info = [], []
    for group in sorted({key[0] for key in keys}):
        indices = np.array([index for index, key in enumerate(keys) if key[0] == group])
        summary = summaries.get(group, [])
        group_scales = [1.0, 1.0]
        if summary:
            numeric_spans, trend_spans, source_weights = np.array(summary).T
            if source_weights.sum() <= 0:
                source_weights = np.ones_like(source_weights)
            for feature, spans in enumerate((numeric_spans, trend_spans)):
                available = np.isfinite(spans) & (source_weights > 0)
                if available.any():
                    median = weighted_median(spans[available], source_weights[available])
                    group_scales[feature] = median if median > 0 else 1.0
        scale, trend_scale = group_scales
        scales[indices] = scale
        trend_scales[indices] = trend_scale
        groups.append((indices, group[0][0] != "categorical"))
        scale_info.append({"axis_kind": group[0][0], "series": group[1], "unit": group[2],
                           "scale": float(scale), "trend_scale": float(trend_scale)})
    columns = [{"axis_kind": group[0][0], "axis_unit": group[0][1], "series": group[1], "unit": group[2],
                "x": float(point) if isinstance(point, (float, np.floating)) else point} for group, point in keys]
    return AlignedCharts(values, scales, columns, groups, scale_info, trend_scales)


def _scaled_residual(left: np.ndarray, right: np.ndarray, scales: np.ndarray) -> np.ndarray:
    error = left - right
    residual = error / scales
    overflow = np.isinf(error)
    if overflow.any():
        # A finite scaled difference can still exist when the raw subtraction overflows.
        residual[overflow] = left[overflow] / scales[overflow] - right[overflow] / scales[overflow]
    return residual


def compare_aligned(left: np.ndarray, right: np.ndarray, groups, *,
                    scales: np.ndarray | float = 1.0,
                    trend_scales: np.ndarray | float = 1.0) -> tuple[float, float | None, float]:
    """Compare aligned values using the corresponding numeric and trend scales."""
    finite_left, finite_right = np.isfinite(left), np.isfinite(right)
    common = finite_left & finite_right
    union = finite_left | finite_right
    coverage = float(common.sum() / union.sum()) if union.any() else 0.0
    if not common.any():
        return 0.0, 0.0, coverage
    scales = np.broadcast_to(scales, left.shape)
    trend_scales = np.broadcast_to(trend_scales, left.shape)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = _scaled_residual(left[common], right[common], scales[common])
        numeric = coverage * float(np.exp(-.5 * np.mean(residual ** 2)))
    squared_error, count = 0.0, 0
    for indices, ordered in groups:
        shared = indices[common[indices]]
        if len(shared) < 2:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            a, b = left[shared], right[shared]
            group_scales = trend_scales[shared]
            if ordered:
                terms = np.diff(a - b) / group_scales[1:]
                if not np.isfinite(terms).all():
                    terms = np.diff(_scaled_residual(a, b, group_scales))
                count += len(terms)
                contribution = float(np.sum(terms ** 2))
            else:
                error = _scaled_residual(a, b, group_scales)
                shifted = error - error[0]
                centered = shifted - np.mean(shifted)
                contribution = float(len(error) * np.sum(centered ** 2))
                count += len(error) * (len(error) - 1) // 2
        squared_error += contribution if np.isfinite(contribution) else np.inf
    structure = None
    if count:
        structure = coverage * float(np.exp(-.5 * squared_error / count))
    return numeric, structure, coverage
