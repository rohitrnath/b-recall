"""Persistent, loopback-only llama.cpp server for Qwen3-VL (CPU only).

* Started lazily on first use; weights stay loaded until close() (or orchestrator restart).
* Bound to 127.0.0.1 on a free port; GPU offload disabled for the LLM (-ngl 0) and the
  vision projector (--no-mmproj-offload); placement verified from the server log.
* Deterministic decoding (temperature 0, top_k 1, fixed seed), prompt caching disabled
  (cache_prompt=false per request, --cache-ram 0, single slot), bounded timeouts.
* The binary is built with LLAMA_CURL=OFF / LLAMA_OPENSSL=OFF and only gets local file paths,
  so it cannot download anything; the Python side blocks non-loopback sockets in --offline mode.
"""
from __future__ import annotations

import atexit
import base64
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from b_recall.utils.logger import get_logger

log = get_logger("b_recall.vlm")


class VLMError(RuntimeError):
    """Server failure, timeout, truncation or invalid output; callers ask for clarification."""

    def __init__(self, kind: str, msg: str, result: "VLMResult | None" = None):
        super().__init__(f"{kind}: {msg}")
        self.kind, self.result = kind, result


@dataclass
class VLMResult:
    text: str
    finish_reason: str | None
    preprocess_ms: float            # client-side resize + JPEG encode + base64 of all images
    request_ms: float               # HTTP request sent -> last byte (server side work + transport)
    ttft_ms: float | None           # request sent -> first streamed content token
    total_ms: float                 # preprocess + request
    prompt_tokens: int | None
    prompt_ms: float | None         # server: prompt processing incl. image tokens (llama.cpp timings)
    output_tokens: int | None
    decode_ms: float | None
    decode_tps: float | None
    image_encode_ms: list = field(default_factory=list)   # mtmd: vision encoder per image (from log)
    image_decode_ms: list = field(default_factory=list)   # mtmd: LLM decode of image tokens (from log)
    image_tokens: list = field(default_factory=list)
    image_sizes: list = field(default_factory=list)       # (w, h) actually sent
    request_bytes: int = 0

    def to_dict(self):
        return dict(self.__dict__)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def encode_image(img_bgr: np.ndarray, max_side: int, quality: int = 92) -> tuple[str, tuple[int, int]]:
    h, w = img_bgr.shape[:2]
    sc = min(1.0, max_side / max(h, w))
    if sc < 1.0:
        img_bgr = cv2.resize(img_bgr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VLMError("preprocess", "JPEG encode failed")
    hh, ww = img_bgr.shape[:2]
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"), (ww, hh)


class LlamaServer:
    """One llama-server child process per configuration (threads)."""

    _live: list["LlamaServer"] = []

    def __init__(self, binary: Path, model: Path, mmproj: Path, threads: int, ctx: int = 4096,
                 log_path: Path | None = None, startup_timeout_s: float = 180.0, seed: int = 42,
                 image_max_tokens: int | None = None, extra_args: list[str] | None = None,
                 request_extra: dict | None = None):
        self.binary, self.model, self.mmproj = Path(binary), Path(model), Path(mmproj)
        self.threads, self.ctx, self.seed = int(threads), int(ctx), int(seed)
        self.log_path = Path(log_path) if log_path else None
        self.startup_timeout_s = startup_timeout_s
        self.image_max_tokens = image_max_tokens
        self.extra_args = extra_args or []
        # extra per-request fields (e.g. LFM3-VL: chat_template_kwargs.enable_thinking=false); None for qwen
        self.request_extra = dict(request_extra or {})
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None
        self.load_ms: float | None = None
        self.placement: dict = {}
        self._log_fh = None
        self._lock = threading.Lock()
        self.n_requests = 0
        self.peak_rss_mb: float | None = None

    # ------------------------------------------------------------ lifecycle
    def command(self) -> list[str]:
        cmd = [str(self.binary), "-m", str(self.model), "--mmproj", str(self.mmproj),
               "--host", "127.0.0.1", "--port", str(self.port),
               "-ngl", "0", "--no-mmproj-offload", "-t", str(self.threads), "-tb", str(self.threads),
               "-c", str(self.ctx), "-np", "1", "-b", "2048", "-ub", "512", "--cache-ram", "0",
               "--no-webui", "-lv", "4", "--seed", str(self.seed), "--temp", "0", "--top-k", "1", "--jinja"]
        if self.image_max_tokens:
            cmd += ["--image-max-tokens", str(self.image_max_tokens)]
        return cmd + self.extra_args

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> float:
        with self._lock:
            if self.running:
                return 0.0
            for p in (self.binary, self.model, self.mmproj):
                if not p.exists():
                    raise VLMError("setup", f"missing {p} (run: python -m b_recall setup --backend qwen)")
            self.port = _free_port()
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_fh = open(self.log_path, "ab")
                self._log_offset = self.log_path.stat().st_size
            env = {k: v for k, v in os.environ.items() if not k.upper().endswith("_PROXY")}
            env["CUDA_VISIBLE_DEVICES"] = ""            # belt and braces: no GPU even if one existed
            t0 = time.perf_counter()
            self.proc = subprocess.Popen(self.command(), stdout=self._log_fh or subprocess.DEVNULL,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                         start_new_session=True)
            LlamaServer._live.append(self)
            deadline = t0 + self.startup_timeout_s
            while time.perf_counter() < deadline:
                if self.proc.poll() is not None:
                    raise VLMError("startup", f"llama-server exited with {self.proc.returncode}; see {self.log_path}")
                try:
                    c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
                    c.request("GET", "/health")
                    r = c.getresponse()
                    body = r.read()
                    c.close()
                    if r.status == 200 and b"ok" in body:
                        break
                except OSError:
                    pass
                time.sleep(0.05)
            else:
                self.stop()
                raise VLMError("startup", "llama-server did not become healthy in time")
            self.load_ms = (time.perf_counter() - t0) * 1000
            self.placement = self.verify_placement()
            log.info("llama-server ready on 127.0.0.1:%s in %.0f ms placement=%s", self.port, self.load_ms,
                     self.placement)
            return self.load_ms

    def hwm_mb(self) -> float | None:
        """Peak resident memory (VmHWM) of the server child process, MB."""
        if not self.running:
            return self.peak_rss_mb
        try:
            for line in open(f"/proc/{self.proc.pid}/status"):
                if line.startswith("VmHWM:"):
                    v = int(line.split()[1]) / 1024
                    self.peak_rss_mb = max(self.peak_rss_mb or 0.0, v)
                    return self.peak_rss_mb
        except OSError:
            pass
        return self.peak_rss_mb

    def stop(self):
        self.hwm_mb()
        p = self.proc
        self.proc = None
        if p is not None and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=5)
                except Exception:
                    pass
        if self._log_fh:
            self._log_fh.close()
            self._log_fh = None
        if self in LlamaServer._live:
            LlamaServer._live.remove(self)

    def log_text(self, since: int = 0) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        with open(self.log_path, "rb") as fh:
            fh.seek(since)
            return fh.read().decode("utf-8", "replace")

    def verify_placement(self) -> dict:
        """Parse the server log: all LLM layers and the vision projector must be on CPU."""
        txt = self.log_text(getattr(self, "_log_offset", 0))
        out = {"llm_gpu_layers": None, "llm_total_layers": None, "mmproj_backend": None, "gpu_devices": [],
               "cpu_only": None}
        m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", txt)
        if m:
            out["llm_gpu_layers"], out["llm_total_layers"] = int(m.group(1)), int(m.group(2))
        m = re.search(r"clip_ctx: CLIP using (\S+) backend", txt) or re.search(r"CLIP using (\S+) backend", txt)
        if m:
            out["mmproj_backend"] = m.group(1)
        out["gpu_devices"] = sorted(set(re.findall(r"using device (\S+) ", txt)))
        cpu_llm = out["llm_gpu_layers"] in (0, None) and not re.search(r"(CUDA|Vulkan|Metal|OpenCL)\d? model buffer", txt)
        cpu_mm = out["mmproj_backend"] in (None, "CPU")
        out["cpu_only"] = bool(cpu_llm and cpu_mm)
        out["evidence"] = [l.strip() for l in txt.splitlines()
                           if re.search(r"offloaded|CLIP using|CPU_Mapped model buffer|CPU model buffer|"
                                        r"load_tensors:|no usable GPU", l)][:12]
        return out

    # ------------------------------------------------------------ inference
    def chat(self, system: str, content: list, schema: dict | None, max_tokens: int, timeout_s: float,
             preprocess_ms: float = 0.0, image_sizes=None, request_bytes: int = 0) -> VLMResult:
        if not self.running:
            self.start()
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
                "seed": self.seed, "max_tokens": int(max_tokens), "n_predict": int(max_tokens),
                "cache_prompt": False, "stream": True, "timings_per_token": False}
        for k, v in self.request_extra.items():
            if k not in body and k not in ("messages", "response_format", "tools", "tool_choice"):
                body[k] = v
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "strict": True,
                                                                             "schema": schema}}
        data = json.dumps(body).encode()
        log_off = self.log_path.stat().st_size if self.log_path and self.log_path.exists() else 0
        t0 = time.perf_counter()
        ttft = None
        text_parts, finish, timings = [], None, {}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout_s)
        try:
            conn.request("POST", "/v1/chat/completions", body=data, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise VLMError("server", f"HTTP {resp.status}: {resp.read()[:300]!r}")
            buf = b""
            while True:
                if time.perf_counter() - t0 > timeout_s:
                    raise VLMError("timeout", f"no complete answer within {timeout_s}s")
                chunk = resp.readline()
                if not chunk:
                    break
                line = chunk.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                ev = json.loads(payload)
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {}).get("content")
                    if d:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000
                        text_parts.append(d)
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if "timings" in ev:
                    timings = ev["timings"]
        except socket.timeout as e:
            raise VLMError("timeout", f"socket timeout after {timeout_s}s") from e
        finally:
            conn.close()
        req_ms = (time.perf_counter() - t0) * 1000
        self.n_requests += 1
        lt = self.log_text(log_off)
        enc, dec, ntok = parse_mtmd_log(lt)
        pn, pms = timings.get("prompt_n"), timings.get("prompt_ms")
        on, oms = timings.get("predicted_n"), timings.get("predicted_ms")
        return VLMResult("".join(text_parts), finish, preprocess_ms, req_ms, ttft, preprocess_ms + req_ms,
                         pn, pms, on, oms, (on / (oms / 1000)) if on and oms else None, enc, dec, ntok,
                         list(image_sizes or []), request_bytes)


_TS = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) ")


def _ts_ms(line: str) -> float | None:
    m = _TS.match(line)
    if not m:
        return None
    mi, se, ms, us = (int(x) for x in m.groups())
    return mi * 60000 + se * 1000 + ms + us / 1000


def parse_mtmd_log(txt: str) -> tuple[list, list, list]:
    """Per image: vision-encoder time (from 'encoding mtmd batch' to 'decoding image batch', i.e. the
    mmproj/ViT forward pass), LLM decode time of the image tokens, and image token count.
    Requires -lv 4 (debug verbosity) so llama.cpp prints these lines."""
    enc, dec, ntok = [], [], []
    t_start = None
    for line in txt.splitlines():
        if "encoding mtmd batch" in line or "encoding image slice" in line:
            t_start = _ts_ms(line)
        elif "decoding image batch" in line:
            t = _ts_ms(line)
            if t_start is not None and t is not None:
                enc.append(round(t - t_start, 1))
            t_start = None
            m = re.search(r"n_tokens_batch = (\d+)", line)
            if m:
                ntok.append(int(m.group(1)))
        else:
            m = re.search(r"image decoded \(batch \d+/\d+\) in (\d+(?:\.\d+)?) ms", line)
            if m:
                dec.append(float(m.group(1)))
    return enc, dec, ntok


def stop_all():
    for s in list(LlamaServer._live):
        s.stop()


atexit.register(stop_all)
