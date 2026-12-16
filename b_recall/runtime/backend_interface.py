"""Backend abstraction: model execution is independent of application logic.

Concrete backends: ONNX Runtime CPU, LiteRT CPU (implemented, measured);
Qualcomm QNN HTP, Adreno GPU (via ORT QNN EP GPU backend) and LiteRT GPU delegate
are declared as future backends - they raise BackendUnavailable on this desktop
and the factory falls back LOUDLY (WARNING log + recorded in backend info).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class BackendUnavailable(RuntimeError):
    pass


@dataclass
class TensorInfo:
    name: str
    shape: list
    dtype: str
    scale: float | None = None        # quantization params (QDQ / int8 TFLite contracts)
    zero_point: int | None = None


@dataclass
class BackendInfo:
    backend: str
    provider: str
    precision: str
    threads: int
    model_path: str
    init_ms: float = 0.0
    fallback_chain: list[str] = field(default_factory=list)


class InferenceBackend(ABC):
    name: str = "abstract"

    @abstractmethod
    def inputs(self) -> list[TensorInfo]: ...

    @abstractmethod
    def outputs(self) -> list[TensorInfo]: ...

    @abstractmethod
    def run(self, feeds: dict[str, np.ndarray]) -> list[np.ndarray]: ...

    @property
    @abstractmethod
    def info(self) -> BackendInfo: ...

    def close(self) -> None:  # pragma: no cover - optional
        pass
