"""Configuration loading. YAML defaults + optional overrides + calibration JSON."""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_YAML = Path(__file__).with_name("default.yaml")


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


@dataclass
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)

    def get(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        cur = self.raw
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value

    def path(self, dotted: str) -> Path:
        p = Path(self.get(dotted))
        return p if p.is_absolute() else REPO_ROOT / p

    @property
    def models_dir(self) -> Path:
        return self.path("paths.models_dir")

    def calibration(self) -> dict:
        p = self.path("paths.calibration")
        if p.exists():
            return json.loads(p.read_text())
        return {}

    def match_thresholds(self) -> tuple[float, float, str]:
        cal = self.calibration().get("object_matching", {})
        if "min_similarity" in cal and "margin" in cal:
            return float(cal["min_similarity"]), float(cal["margin"]), "calibrated"
        return (float(self.get("embedder.fallback_min_similarity")),
                float(self.get("embedder.fallback_margin")), "fallback-uncalibrated")


def load_settings(overrides: dict | None = None, yaml_path: str | Path | None = None) -> Settings:
    data = yaml.safe_load(DEFAULT_YAML.read_text())
    if yaml_path:
        _deep_update(data, yaml.safe_load(Path(yaml_path).read_text()) or {})
    if overrides:
        _deep_update(data, copy.deepcopy(overrides))
    return Settings(data)


def pipeline_settings(pipeline="lightweight", orchestrator="rules", detector_conf=None):
    """Keep CLI, GUI, and full-frame replay on identical routing and quality gates."""
    if pipeline not in ("lightweight", "generic"):
        raise ValueError("Choose lightweight or generic")
    s = load_settings({"agent": {"live": True, "intent_parser": orchestrator},
                       "photos": {"pipeline": pipeline, "use_vlm": True}})
    s.set("agent.confirmation_timeout_s", s.get("agent.live_confirmation_timeout_s"))
    if detector_conf is not None:
        s.set("detector.conf_threshold", detector_conf)
    return s
