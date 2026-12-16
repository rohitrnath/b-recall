"""CPU backends (ONNX Runtime, LiteRT) + factory with explicit fallback chain."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from b_recall.runtime.backend_interface import (BackendInfo, BackendUnavailable,
                                                InferenceBackend, TensorInfo)
from b_recall.utils.logger import get_logger

log = get_logger("b_recall.runtime")


class OrtCpuBackend(InferenceBackend):
    name = "onnxruntime-cpu"

    def __init__(self, model_path: str | Path, threads: int = 1, inter_threads: int = 1,
                 profile: bool = False):
        import onnxruntime as ort

        try:  # telemetry off (no-op on Linux builds, effective on Windows)
            ort.disable_telemetry_events()
        except Exception:
            pass
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = int(inter_threads)
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0" if threads == 1 else "1")
        so.log_severity_level = 3
        if profile:
            so.enable_profiling = True
        t0 = time.perf_counter_ns()
        self.sess = ort.InferenceSession(str(model_path), sess_options=so,
                                         providers=["CPUExecutionProvider"])
        init_ms = (time.perf_counter_ns() - t0) / 1e6
        self._info = BackendInfo(self.name, "CPUExecutionProvider", "fp32", int(threads),
                                 str(model_path), init_ms)
        self._in = [TensorInfo(i.name, list(i.shape), i.type) for i in self.sess.get_inputs()]
        self._out = [TensorInfo(o.name, list(o.shape), o.type) for o in self.sess.get_outputs()]
        self._out_names = [o.name for o in self._out]

    def inputs(self):
        return self._in

    def outputs(self):
        return self._out

    def run(self, feeds):
        return self.sess.run(self._out_names, feeds)

    @property
    def info(self):
        return self._info

    def metadata(self) -> dict:
        return dict(self.sess.get_modelmeta().custom_metadata_map)


class LiteRtCpuBackend(InferenceBackend):
    name = "litert-cpu"

    def __init__(self, model_path: str | Path, threads: int = 1):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:  # compatible fallback runtime
            try:
                from tflite_runtime.interpreter import Interpreter  # type: ignore
            except ImportError as e:
                raise BackendUnavailable("no LiteRT/TFLite runtime installed") from e
        t0 = time.perf_counter_ns()
        self.it = Interpreter(model_path=str(model_path), num_threads=int(threads))
        self.it.allocate_tensors()
        init_ms = (time.perf_counter_ns() - t0) / 1e6
        self._info = BackendInfo(self.name, "XNNPACK(CPU)", "fp32", int(threads), str(model_path), init_ms)
        self._ind = self.it.get_input_details()
        self._outd = self.it.get_output_details()

        def ti(d):
            q = d.get("quantization", (0.0, 0))
            return TensorInfo(d["name"], [int(x) for x in d["shape"]], np.dtype(d["dtype"]).name,
                              float(q[0]) or None, int(q[1]) if q[0] else None)

        self._in = [ti(d) for d in self._ind]
        self._out = [ti(d) for d in self._outd]

    def inputs(self):
        return self._in

    def outputs(self):
        return self._out

    def run(self, feeds):
        for d in self._ind:
            arr = feeds[d["name"]] if d["name"] in feeds else next(iter(feeds.values()))
            self.it.set_tensor(d["index"], arr)
        self.it.invoke()
        return [self.it.get_tensor(d["index"]).copy() for d in self._outd]

    @property
    def info(self):
        return self._info


class QnnHtpBackend(InferenceBackend):
    """Future: ONNX Runtime QNN Execution Provider (HTP backend, libQnnHtp.so) on AR1 Gen 1.

    Requires an ARM64 onnxruntime-qnn build and a static-shape QDQ INT8 ONNX model.
    Never claimed as executed on this desktop.
    """
    name = "qnn-htp"

    def __init__(self, model_path, threads=1, **kw):
        import onnxruntime as ort

        if "QNNExecutionProvider" not in ort.get_available_providers():
            raise BackendUnavailable("QNNExecutionProvider not available in this onnxruntime build")
        raise BackendUnavailable("QNN HTP path requires a QDQ model contract + physical HTP; not wired on desktop")

    def inputs(self):  # pragma: no cover
        return []

    def outputs(self):  # pragma: no cover
        return []

    def run(self, feeds):  # pragma: no cover
        raise BackendUnavailable("qnn-htp")

    @property
    def info(self):  # pragma: no cover
        raise BackendUnavailable("qnn-htp")


class _Unavailable(InferenceBackend):
    def __init__(self, *a, reason="", **k):
        raise BackendUnavailable(reason)

    def inputs(self):  # pragma: no cover
        return []

    def outputs(self):  # pragma: no cover
        return []

    def run(self, feeds):  # pragma: no cover
        return []

    @property
    def info(self):  # pragma: no cover
        return None


class AdrenoGpuBackend(_Unavailable):
    name = "adreno-gpu"

    def __init__(self, *a, **k):
        super().__init__(reason="Adreno GPU (QNN GPU / OpenCL) backend only exists on device")


class LiteRtGpuBackend(_Unavailable):
    name = "litert-gpu"

    def __init__(self, *a, **k):
        super().__init__(reason="LiteRT GPU delegate not available on this desktop build")


REGISTRY = {
    "onnxruntime-cpu": OrtCpuBackend,
    "litert-cpu": LiteRtCpuBackend,
    "qnn-htp": QnnHtpBackend,
    "adreno-gpu": AdrenoGpuBackend,
    "litert-gpu": LiteRtGpuBackend,
}

FORMAT_BACKENDS = {".onnx": ["qnn-htp", "onnxruntime-cpu"], ".tflite": ["litert-gpu", "litert-cpu"]}


def create_backend(model_path: str | Path, threads: int = 1, preferred: list[str] | None = None,
                   **kw) -> InferenceBackend:
    """Create the first available backend for a model; every fallback is logged at WARNING."""
    ext = Path(model_path).suffix.lower()
    chain = list(preferred) if preferred else ["onnxruntime-cpu" if ext == ".onnx" else "litert-cpu"]
    chain = [c for c in chain if c in FORMAT_BACKENDS.get(ext, chain)] or FORMAT_BACKENDS.get(ext, [])[-1:]
    tried: list[str] = []
    for name in chain:
        try:
            b = REGISTRY[name](model_path, threads=threads, **kw)
            b.info.fallback_chain = tried + [name]
            if tried:
                log.warning("backend fallback for %s: %s -> %s", Path(model_path).name, tried, name)
            return b
        except BackendUnavailable as e:
            tried.append(f"{name}(unavailable: {e})")
    raise BackendUnavailable(f"no backend for {model_path}: {tried}")
