"""Generate agent weather charts with real Open-Meteo data and Qwen JSON replies.

Example: python -m decentralized_truth_discovery.examples.generate_weather_picture_dataset
    --agents 2 --batches 2 --days-per-batch 8 --start-date 2025-01-01 --output output_dir
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import requests


WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
BEIJING_TIME = timezone(timedelta(hours=8))
PALETTE = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706", "#0891b2"]
LINE_STYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v"]
BEIJING_CITY = {"id": "BEIJING", "name": "北京", "name_en": "Beijing"}
CITIES_FILE = Path(__file__).with_name("weather_cities_300.json")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def request_json(session, method, url, *, attempts, timeout, secret="", **kwargs):
    for attempt in range(attempts):
        try:
            response = session.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(f"Network request failed for {url.split('?')[0]} ({type(exc).__name__}).") from None
            time.sleep(min(2 ** attempt, 8))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 8))
                continue
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError(f"HTTP {response.status_code} returned a non-JSON response.") from None
        if not response.ok:
            error = payload.get("error", payload) if isinstance(payload, dict) else {}
            message = str(error.get("message", error.get("reason", "request rejected"))) if isinstance(error, dict) else str(error)
            if secret:
                message = message.replace(secret, "[REDACTED]")
            raise RuntimeError(f"HTTP {response.status_code}: {message[:240]}")
        return payload
    raise RuntimeError("Request attempts exhausted.")


def weather_rows(payload, start: date, end: date):
    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    values = daily.get("temperature_2m_mean", [])
    expected = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    if dates != expected or len(values) != len(expected):
        raise ValueError("Weather response does not cover every requested calendar day.")
    rows = []
    for day, value in zip(dates, values):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Missing or invalid weather temperature on {day}.")
        rows.append({"date": day, "temperature_c": float(value)})
    if payload.get("daily_units", {}).get("temperature_2m_mean") != "°C":
        raise ValueError("Weather provider must return Celsius temperatures.")
    return rows


def fetch_weather(session, output, config, *, attempts, timeout):
    start = date.fromisoformat(config["start_date"])
    end = start + timedelta(days=config["batches"] * config["days_per_batch"] - 1)
    params = {
        "latitude": 39.9042, "longitude": 116.4074,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "temperature_2m_mean", "timezone": "Asia/Shanghai",
        "models": config["weather_model"], "temperature_unit": "celsius",
    }
    cache = output / "weather_source.json"
    if cache.exists():
        source = read_json(cache)
        if source.get("request") != params:
            raise ValueError("Existing weather cache belongs to another date range. Choose a new output directory.")
    else:
        print(f"Fetching Beijing daily mean temperature, {start} to {end} ...", flush=True)
        payload = request_json(session, "GET", WEATHER_URL, params=params, attempts=attempts, timeout=timeout)
        weather_rows(payload, start, end)
        source = {
            "provider": "Open-Meteo Historical Weather API", "dataset": config["weather_model"],
            "attribution": "Weather data by Open-Meteo.com, CC BY 4.0",
            "url": WEATHER_URL, "request": params,
            "fetched_at": datetime.now(timezone.utc).isoformat(), "response": payload,
        }
        write_json(cache, source)
    return weather_rows(source["response"], start, end)


def chart_messages(rows, agent, batch_index, city=None):
    city = city or BEIJING_CITY
    schema = {
        "title": city["name_en"] + " Daily Mean Temperature",
        "dates": [row["date"] for row in rows],
        "temperatures_c": [row["temperature_c"] for row in rows],
        "style": {"color": PALETTE[0], "line_style": "-", "marker": "o", "width": 1000, "height": 600},
    }
    instructions = (
        f"你是 {agent}，正在回答第 {batch_index} 个{city['name']}气温图表任务。"
        "根据提供的真实历史日平均气温生成单条折线图配置，只输出一个 JSON 对象。"
        "dates 与 temperatures_c 必须逐项使用给定数据。"
        f"图表标题使用英文并包含城市名 {city['name_en']}。"
        "你可以独立选择配色、线型、标记和尺寸。"
        f"color 从 {PALETTE} 选择，line_style 从 {LINE_STYLES} 选择，marker 从 {MARKERS} 选择。"
        "width 从 [960,1000,1200] 选择，height 从 [540,600,675] 选择。"
        "输出格式示例及本次数据如下。\n" + json.dumps(schema, ensure_ascii=False)
    )
    return [
        {"role": "system", "content": "你负责把已提供的天气数据转换为可绘图的 JSON 配置，准确保留日期、顺序和温度。"},
        {"role": "user", "content": instructions},
    ]


def validate_spec(spec, rows, city=None):
    city = city or BEIJING_CITY
    if not isinstance(spec, dict) or spec.get("dates") != [row["date"] for row in rows]:
        raise ValueError("Qwen dates must exactly match the supplied dates in order.")
    values = spec.get("temperatures_c")
    if not isinstance(values, list) or len(values) != len(rows):
        raise ValueError("Qwen must return one temperature per supplied date.")
    for value, row in zip(values, rows):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isclose(value, row["temperature_c"], rel_tol=0, abs_tol=1e-6):
            raise ValueError("Qwen changed a supplied temperature.")
    title = spec.get("title")
    if not isinstance(title, str) or city["name_en"].lower() not in title.lower() or not 1 <= len(title) <= 100 or not title.isascii():
        raise ValueError(f"Chart title must be short English text containing {city['name_en']}.")
    style = spec.get("style")
    if not isinstance(style, dict):
        raise ValueError("Qwen must return a chart style object.")
    choices = {
        "color": PALETTE, "line_style": LINE_STYLES, "marker": MARKERS,
        "width": [960, 1000, 1200], "height": [540, 600, 675],
    }
    for name, allowed in choices.items():
        if style.get(name) not in allowed:
            raise ValueError(f"Qwen returned an unsupported {name}.")
    return spec


def call_qwen(session, rows, agent, batch_index, config, api_key, *, attempts, timeout, city=None):
    messages = chart_messages(rows, agent, batch_index, city)
    for attempt in range(attempts):
        payload = {
            "model": config["model"], "messages": messages,
            "response_format": {"type": "json_object"}, "enable_thinking": False,
            "temperature": 0.7, "max_tokens": 2048,
        }
        completion = request_json(
            session, "POST", config["api_base"] + "/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload, attempts=attempts, timeout=timeout, secret=api_key,
        )
        try:
            choice = completion["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise ValueError("Qwen reply did not finish normally.")
            content = choice["message"]["content"]
            spec = validate_spec(json.loads(content), rows, city)
            return {"request": payload, "completion": completion, "spec": spec}
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if attempt + 1 == attempts:
                raise RuntimeError(f"Qwen chart JSON failed validation: {exc}") from None
            messages = messages + [{"role": "user", "content": f"上一次配置校验失败：{exc}。请重新根据原始数据输出完整 JSON。"}]
    raise RuntimeError("Qwen chart attempts exhausted.")


def render_chart(spec, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = spec["style"]
    values = spec["temperatures_c"]
    fig, axis = plt.subplots(figsize=(style["width"] / 100, style["height"] / 100), dpi=100)
    try:
        positions = list(range(len(values)))
        axis.plot(positions, values, color=style["color"], linestyle=style["line_style"], marker=style["marker"], linewidth=2)
        axis.set_xticks(positions, spec["dates"], rotation=35, ha="right")
        axis.set_title(spec["title"])
        axis.set_xlabel("Date (Asia/Shanghai)")
        axis.set_ylabel("Daily mean temperature (C)")
        padding = max(1, (max(values) - min(values)) * 0.15)
        axis.set_ylim(min(values) - padding, max(values) + padding)
        axis.grid(alpha=0.25)
        for position, value in zip(positions, values):
            axis.annotate(f"{value:g}", (position, value), xytext=(0, 7), textcoords="offset points", ha="center")
        fig.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            fig.savefig(temporary, format="png")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    finally:
        plt.close(fig)


def load_cities(count):
    catalog = read_json(CITIES_FILE)
    cities = catalog["cities"]
    if not 1 <= count <= len(cities):
        raise ValueError(f"City mode supports between 1 and {len(cities)} batches.")
    if len({city["id"] for city in cities}) != len(cities):
        raise ValueError("The bundled city catalog has duplicate city IDs.")
    return cities[:count], {name: value for name, value in catalog.items() if name != "cities"}


def city_weather(session, city, config, *, attempts, timeout):
    params = {
        "latitude": city["latitude"], "longitude": city["longitude"],
        "start_date": config["start_date"], "end_date": config["end_date"],
        "daily": "temperature_2m_mean", "timezone": "Asia/Shanghai",
        "models": config["weather_model"], "temperature_unit": "celsius",
    }
    payload = request_json(session, "GET", WEATHER_URL, params=params, attempts=attempts, timeout=timeout)
    weather_rows(payload, date.fromisoformat(config["start_date"]), date.fromisoformat(config["end_date"]))
    return {
        "provider": "Open-Meteo Historical Weather API", "dataset": config["weather_model"],
        "attribution": "Weather data by Open-Meteo.com, CC BY 4.0",
        "url": WEATHER_URL, "request": params,
        "fetched_at": datetime.now(timezone.utc).isoformat(), "response": payload,
    }


def valid_png(path):
    """Detect missing or corrupt charts that can be redrawn from a saved reply."""
    from PIL import Image

    if not path.exists():
        return False
    try:
        with Image.open(path) as chart:
            chart.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def generate_city_dataset(*, output, agents, batches, days_per_batch, start, end, model,
                          api_base, api_key, weather_model, attempts, timeout, session):
    cities, catalog_source = load_cities(batches)
    config = {
        "generator_version": 2, "batch_mode": "cities", "agents": agents, "batches": batches,
        "days_per_batch": days_per_batch, "start_date": start.isoformat(), "end_date": end.isoformat(),
        "model": model, "api_base": api_base.rstrip("/"), "weather_model": weather_model,
        "temperature_variable": "temperature_2m_mean", "timezone": "Asia/Shanghai", "unit": "C",
        "cities": cities, "city_catalog_source": catalog_source,
    }
    dataset_path = output / "demo.json"
    manifest = output / "generation_config.json"
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError("Output directory has another generation configuration. Choose a new output directory.")
    if dataset_path.exists() and not manifest.exists():
        raise ValueError("Output contains a dataset without this generator's manifest. Choose a new output directory.")
    write_json(manifest, config)
    result = read_json(dataset_path) if dataset_path.exists() else {"job": {"batches": []}}
    job = result["job"]
    write_json(dataset_path, result)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    owns_session = session is None
    session = session if session is not None else requests.Session()
    try:
        # Check and persist all city weather before making the first paid request.
        all_rows = {}
        for batch_index, city in enumerate(cities, 1):
            weather_path = output / "weather_sources" / f"{city['id']}.json"
            if weather_path.exists():
                source = read_json(weather_path)
            else:
                print(f"Weather {batch_index}/{batches}: {city['name_en']}, {start} to {end}", flush=True)
                source = city_weather(
                    session, city, config, attempts=attempts, timeout=timeout,
                )
                write_json(weather_path, source)
            try:
                all_rows[city["id"]] = weather_rows(source["response"], start, end)
            except ValueError as exc:
                raise ValueError(f"Weather unavailable for {city['name_en']}: {exc}") from None
        for batch_index, city in enumerate(cities, 1):
            rows = all_rows[city["id"]]
            first, last = start.isoformat(), end.isoformat()
            object_name = f"{first}至{last}{city['name']}市日平均气温变化"
            items = []
            for agent_number in range(1, agents + 1):
                agent = f"agent-{agent_number}"
                name = f"{city['id']}_{city['name_en']}_{start:%Y%m%d}_{end:%Y%m%d}.png"
                relative_path = Path("images") / agent / name
                image_path = output / relative_path
                checkpoint = output / "agent_responses" / agent / Path(name).with_suffix(".json")
                fingerprint = hashlib.sha256(json.dumps({
                    "config_hash": config_hash, "city_id": city["id"], "agent": agent, "rows": rows,
                }, sort_keys=True).encode()).hexdigest()
                if checkpoint.exists():
                    record = read_json(checkpoint)
                    if record.get("input_hash") != fingerprint:
                        raise ValueError(f"Chart checkpoint belongs to other inputs: {image_path}")
                    validate_spec(record["spec"], rows, city)
                    print(f"Batch {batch_index}/{batches}, {agent}: using saved Qwen reply", flush=True)
                else:
                    print(f"Batch {batch_index}/{batches}, {city['name_en']}, {agent}: requesting {model} ...", flush=True)
                    record = call_qwen(
                        session, rows, agent, batch_index, config, api_key,
                        attempts=attempts, timeout=timeout, city=city,
                    )
                    record["input_hash"] = fingerprint
                    write_json(checkpoint, record)
                if not valid_png(image_path):
                    render_chart(record["spec"], image_path)
                items.append({"agent": agent, "object": object_name, "response": relative_path.as_posix()})
            batch = {
                "articleTimestamp": last + "T00:00:00+08:00", "batchIndex": batch_index,
                "itemCount": len(items), "items": items,
            }
            if len(job["batches"]) >= batch_index:
                job["batches"][batch_index - 1] = batch
            else:
                job["batches"].append(batch)
            write_json(dataset_path, result)
            print(f"Saved city batch {batch_index}/{batches}: {len(items)} charts", flush=True)
        return result
    finally:
        if owns_session:
            session.close()


def generate_dataset(*, output, agents=2, batches=2, days_per_batch=8, start_date="2025-01-01",
                     model="qwen-plus", api_base=QWEN_BASE_URL, api_key="", attempts=3, timeout=120,
                     session=None, batch_mode="time", weather_model=None):
    for name, value in (("agents", agents), ("batches", batches), ("days_per_batch", days_per_batch), ("attempts", attempts)):
        if isinstance(value, bool) or not isinstance(value, int) or value < (2 if name == "days_per_batch" else 1):
            raise ValueError(f"{name} must be a positive integer (days_per_batch >= 2).")
    if not api_key.strip():
        raise ValueError("Set DASHSCOPE_API_KEY to your Alibaba Cloud Model Studio API key first.")
    if batch_mode not in {"time", "cities"}:
        raise ValueError("batch_mode must be time or cities.")
    if weather_model not in {None, "best_match", "era5", "ecmwf_ifs"}:
        raise ValueError("Unsupported historical weather model.")
    start = date.fromisoformat(start_date)
    total_days = days_per_batch if batch_mode == "cities" else batches * days_per_batch
    end = start + timedelta(days=total_days - 1)
    if end >= datetime.now(BEIJING_TIME).date():
        raise ValueError("The requested historical period must end before today.")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite.")
    output = Path(output).resolve()
    if batch_mode == "cities":
        return generate_city_dataset(
            output=output, agents=agents, batches=batches, days_per_batch=days_per_batch,
            start=start, end=end, model=model, api_base=api_base, api_key=api_key,
            weather_model=weather_model or "best_match", attempts=attempts, timeout=timeout, session=session,
        )
    config = {
        "agents": agents, "batches": batches, "days_per_batch": days_per_batch,
        "start_date": start.isoformat(), "model": model, "api_base": api_base.rstrip("/"),
        "temperature_variable": "temperature_2m_mean", "timezone": "Asia/Shanghai",
        "unit": "C", "latitude": 39.9042, "longitude": 116.4074, "weather_model": weather_model or "era5",
    }
    manifest = output / "generation_config.json"
    if manifest.exists() and read_json(manifest) != config:
        raise ValueError("Output directory has another generation configuration. Choose a new output directory.")
    if not manifest.exists() and (output / "demo.json").exists():
        raise ValueError("Output already contains a dataset without this generator's manifest. Choose a new output directory.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(manifest, config)
    owns_session = session is None
    session = session if session is not None else requests.Session()
    try:
        rows = fetch_weather(session, output, config, attempts=attempts, timeout=timeout)
        result = {"job": {"generation": config, "complete": False, "batches": []}}
        for batch_index in range(1, batches + 1):
            offset = (batch_index - 1) * days_per_batch
            block = rows[offset:offset + days_per_batch]
            first, last = block[0]["date"], block[-1]["date"]
            object_name = f"{first}至{last}北京市日平均气温变化"
            items = []
            for agent_number in range(1, agents + 1):
                agent = f"agent-{agent_number}"
                name = f"Beijing_{first.replace('-', '')}_{last.replace('-', '')}"
                checkpoint = output / "agent_responses" / agent / f"{name}.json"
                fingerprint = hashlib.sha256(json.dumps({"config": config, "agent": agent, "rows": block}, sort_keys=True).encode()).hexdigest()
                if checkpoint.exists():
                    record = read_json(checkpoint)
                    if record.get("input_hash") != fingerprint:
                        raise ValueError(f"Checkpoint inputs changed: {checkpoint}")
                    validate_spec(record["spec"], block)
                    print(f"Batch {batch_index}/{batches}, {agent}: using saved Qwen reply", flush=True)
                else:
                    print(f"Batch {batch_index}/{batches}, {agent}: requesting {model} ...", flush=True)
                    record = call_qwen(session, block, agent, batch_index, config, api_key, attempts=attempts, timeout=timeout)
                    record["input_hash"] = fingerprint
                    write_json(checkpoint, record)
                relative_path = Path("images") / agent / f"{name}.png"
                render_chart(record["spec"], output / relative_path)
                items.append({"agent": agent, "object": object_name, "response": relative_path.as_posix()})
            result["job"]["batches"].append({
                "articleTimestamp": last + "T00:00:00+08:00", "batchIndex": batch_index,
                "itemCount": len(items), "window_start": first + "T00:00:00+08:00",
                "window_end": last + "T00:00:00+08:00", "unit": "C", "timezone": "Asia/Shanghai",
                "variable": "BEIJING_TEMPERATURE", "items": items,
            })
            result["job"]["complete"] = batch_index == batches
            write_json(output / "demo.json", result)
            print(f"Saved batch {batch_index}: {len(items)} charts", flush=True)
        return result
    finally:
        if owns_session:
            session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--days-per-batch", type=int, default=8)
    parser.add_argument("--start-date", default="2025-01-01")
    parser.add_argument("--batch-mode", choices=["time", "cities"], default="time",
                        help="time: consecutive Beijing windows; cities: same window in distinct Chinese cities")
    parser.add_argument("--weather-model", choices=["best_match", "era5", "ecmwf_ifs"], default=None,
                        help="Defaults to best_match for cities, era5 for time")
    parser.add_argument("--model", default="qwen-plus")
    parser.add_argument("--api-base", default=os.environ.get("DASHSCOPE_BASE_URL", QWEN_BASE_URL))
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    try:
        generate_dataset(**vars(args), api_key=os.environ.get("DASHSCOPE_API_KEY", ""))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Generation failed: {exc}\n")
    print(f"Dataset ready: {(args.output / 'demo.json').resolve()}")


if __name__ == "__main__":
    main()
