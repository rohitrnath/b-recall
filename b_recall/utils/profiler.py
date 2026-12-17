"""Stage-level profiler (time.perf_counter_ns) and process resource monitor (psutil)."""
from __future__ import annotations

import os
import statistics
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil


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

    def summary(self) -> dict[str, dict[str, float]]:
        groups: dict[str, list[float]] = {}
        for r in self.records:
            groups.setdefault(r.name, []).append(r.ms)
        return {k: {"n": len(v), "mean_ms": statistics.fmean(v), "total_ms": sum(v)} for k, v in groups.items()}


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    import numpy as np

    a = np.asarray(samples_ms, dtype=np.float64)
    if a.size == 0:
        return {}
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "median_ms": float(np.median(a)),
        "p90_ms": float(np.percentile(a, 90)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "std_ms": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "throughput_per_s": float(1000.0 / a.mean()) if a.mean() > 0 else 0.0,
    }


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def peak_rss_mb() -> float:
    """Process peak RSS (high-water mark) in MB.
    Linux: VmHWM from /proc/self/status (per address space, reset by exec). ru_maxrss is NOT used on Linux because
    it survives fork+exec and can report the parent process's peak for benchmark subprocesses."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024 / 1e6
    except OSError:
        pass
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6
    except Exception:  # Windows
        mi = psutil.Process(os.getpid()).memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 1e6


class ResourceSampler:
    """Background sampler of process RSS and CPU% while a block runs."""

    def __init__(self, interval_s: float = 0.02):
        self.interval = interval_s
        self.proc = psutil.Process(os.getpid())
        self.max_rss = 0
        self._stop = threading.Event()
        self._t: threading.Thread | None = None
        self.cpu_percent = 0.0

    def _run(self):
        while not self._stop.is_set():
            try:
                self.max_rss = max(self.max_rss, self.proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self):
        self._cpu0 = self.proc.cpu_times()
        self._w0 = time.perf_counter()
        self.max_rss = self.proc.memory_info().rss
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._t:
            self._t.join()
        c1 = self.proc.cpu_times()
        wall = time.perf_counter() - self._w0
        cpu = (c1.user - self._cpu0.user) + (c1.system - self._cpu0.system)
        # percent of ONE core (100% == one core fully busy)
        self.cpu_percent = 100.0 * cpu / wall if wall > 0 else 0.0
        self.max_rss = max(self.max_rss, self.proc.memory_info().rss)
        return False
