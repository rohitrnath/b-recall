"""Stage-level profiler (time.perf_counter_ns)."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class StageRecord:
    name: str
    ms: float


@dataclass
class Profiler:
    records: list[StageRecord] = field(default_factory=list)
    enabled: bool = True

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            if self.enabled:
                self.records.append(StageRecord(name, (time.perf_counter_ns() - t0) / 1e6))

    def add(self, name: str, ms: float) -> None:
        self.records.append(StageRecord(name, ms))

    def reset(self) -> None:
        self.records.clear()

    def totals(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in self.records:
            out[r.name] = out.get(r.name, 0.0) + r.ms
        return out
