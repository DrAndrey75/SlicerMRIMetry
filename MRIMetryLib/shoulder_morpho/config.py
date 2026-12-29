from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


def _find_resources_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "Resources",                      # Source tree layout: <repo>/Resources
        here.parents[1] / "SlicerMRIMetryResources",        # CMake installed layout
        here.parents[2] / "SlicerMRIMetryResources",        # Alternate installed layout
        here.parent.parent / "configs",                     # Fallback
    ]
    for c in candidates:
        if (c / "configs" / "default.yaml").is_file() or (c / "default.yaml").is_file():
            return c
    return candidates[0]


def _resolve_resource(rel_path: str) -> Path:
    res = _find_resources_dir()
    p = res / rel_path
    if p.is_file():
        return p
    alt = res / Path(rel_path).name
    if alt.is_file():
        return alt
    return p


DEFAULT_CONFIG_PATH = _resolve_resource("configs/default.yaml")
DEFAULT_REGISTRY_MAPPING_PATH = _resolve_resource("configs/registry_mapping_v1_1.yaml")
DEFAULT_LABEL_SCHEMA_PATH = _resolve_resource("label_schemas/shoulder_master_v3.json")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    paths = cfg.setdefault("paths", {})
    if not paths.get("label_schema"):
        paths["label_schema"] = str(DEFAULT_LABEL_SCHEMA_PATH)
    return cfg


def load_registry_mapping(path: str | Path | None = None) -> dict[str, Any]:
    map_path = Path(path) if path else DEFAULT_REGISTRY_MAPPING_PATH
    with open(map_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
