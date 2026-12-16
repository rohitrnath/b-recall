"""Structured logging to console + JSONL execution log."""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

_CONFIGURED = False


def get_logger(name: str = "b_recall") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        root = logging.getLogger("b_recall")
        root.addHandler(h)
        root.setLevel(logging.INFO)
        _CONFIGURED = True
    return logging.getLogger(name)


class EventLog:
    """Append-only JSONL execution log (one JSON object per event)."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **data) -> None:
        if not self.path:
            return
        rec = {"t": time.time(), "event": event, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
