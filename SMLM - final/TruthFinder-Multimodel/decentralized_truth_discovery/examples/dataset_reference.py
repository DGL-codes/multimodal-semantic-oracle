"""Locate a dataset's independent evaluation manifest, with legacy fallback."""
import json
from pathlib import Path


def reference_input(clean_input: Path, explicit: Path | None = None) -> Path | None:
    clean_input = clean_input.resolve()
    root = clean_input.parent
    config_file = root / "generation_config.json"
    configured = None
    if config_file.is_file():
        configured = json.loads(config_file.read_text(encoding="utf-8")).get("reference_input")
    conventional = root / "reference" / clean_input.name
    separate = (root / configured).resolve() if configured else None
    if separate is not None and (not separate.is_relative_to(root) or separate == clean_input):
        raise ValueError(f"Invalid independent reference in {config_file}: {configured}")
    if separate is None and conventional.is_file():
        separate = conventional.resolve()
    if explicit is not None:
        explicit = explicit.resolve()
        if separate is not None and explicit == clean_input:
            raise ValueError(f"The candidate manifest cannot serve as the independent reference: {clean_input}")
        return explicit
    if separate is not None and not separate.is_file():
        raise FileNotFoundError(f"Missing independent reference manifest: {separate}")
    return separate
