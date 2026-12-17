"""Single-model CPU benchmark, run in its OWN subprocess so memory numbers are per model.

python -m b_recall.benchmarks.model_bench --model yolov8n --threads 1 --warmup 10 --runs 100
Prints one JSON object on stdout."""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from b_recall.utils.profiler import ResourceSampler, latency_stats, peak_rss_mb, rss_mb


def _vision_setup(name, threads):
    import cv2

    from b_recall.benchmarks.common import REPO_ROOT, S, gt

    g = gt()
    if name.startswith("det:"):
        from b_recall.vision.detector import make_detector

        t0 = time.perf_counter_ns()
        m = make_detector(S, threads=threads, name=name[4:])
        init = (time.perf_counter_ns() - t0) / 1e6
        x, _, _ = m.preprocess(cv2.imread(str(REPO_ROOT / g["objects"]["story"]["scan_shelf"])))
        return m.backend, init, (lambda: m.infer(x)), list(x.shape), "float32"
    if name == "yolov8n":
        from b_recall.vision.detector import YoloV8Detector

        t0 = time.perf_counter_ns()
        m = YoloV8Detector(S.models_dir / "yolov8n.onnx", threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        x, _, _ = m.preprocess(cv2.imread(str(REPO_ROOT / g["objects"]["story"]["scan_shelf"])))
        return m.backend, init, (lambda: m.infer(x)), list(x.shape), "float32"
    if name == "mobilenet_v3_small":
        from b_recall.vision.embedder import MobileNetV3Embedder

        t0 = time.perf_counter_ns()
        m = MobileNetV3Embedder(S.models_dir / "mobilenet_v3_small.tflite", threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        im = cv2.imread(str(REPO_ROOT / g["objects"]["story"]["register"][0]))
        x = m.preprocess(im[250:620, 530:750])
        return m.backend, init, (lambda: m.backend.run({m.input_name: x})), list(x.shape), "float32"
    if name == "tinyclip_vision":
        from b_recall.vision.embedder import TinyClipEmbedder

        t0 = time.perf_counter_ns()
        m = TinyClipEmbedder(S.models_dir / S.get("tinyclip.vision_model"), threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        im = cv2.imread(str(REPO_ROOT / g["objects"]["story"]["register"][0]))
        x = m.preprocess(im[250:620, 530:750])
        return m.backend, init, (lambda: m.backend.run({m.input_name: x})), list(x.shape), "float32"
    if name == "tinyclip_text":
        from b_recall.vision.embedder import TinyClipTextEncoder

        t0 = time.perf_counter_ns()
        m = TinyClipTextEncoder(S.models_dir / S.get("tinyclip.text_model"), S.models_dir / S.get("tinyclip.tokenizer"), threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        ids, am = m.encode_ids("my water bottle")
        return m.backend, init, (lambda: m.backend.run({"input_ids": ids, "attention_mask": am})), list(ids.shape), "int64"
    from b_recall.vision.ocr import TextDetector, TextRecognizer
    from b_recall.vision.preprocessing import perspective_crop

    frame = cv2.imread(str(REPO_ROOT / g["parking"][0]["frames"][0]))
    if name == "ppocrv5_det":
        t0 = time.perf_counter_ns()
        m = TextDetector(S.models_dir / "ch_PP-OCRv5_det_mobile.onnx", threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        x, _ = m.preprocess(frame)
        return m.backend, init, (lambda: m.infer(x)), list(x.shape), "float32"
    if name == "ppocrv5_rec":
        det = TextDetector(S.models_dir / "ch_PP-OCRv5_det_mobile.onnx", threads=threads)
        x0, sc = det.preprocess(frame)
        boxes, _ = det.postprocess(det.infer(x0), sc)
        crop = perspective_crop(frame, boxes[-1])
        del det
        t0 = time.perf_counter_ns()
        m = TextRecognizer(S.models_dir / "en_PP-OCRv5_rec_mobile.onnx", threads=threads)
        init = (time.perf_counter_ns() - t0) / 1e6
        x = m.preprocess(crop)
        return m.backend, init, (lambda: m.infer(x)), list(x.shape), "float32"
    raise KeyError(name)


def bench_vision(name, threads, warmup, runs):
    base = rss_mb()
    backend, init_ms, fn, in_shape, dtype = _vision_setup(name, threads)
    after_load = rss_mb()
    t0 = time.perf_counter_ns()
    out = fn()
    first = (time.perf_counter_ns() - t0) / 1e6
    out_shape = [list(o.shape) for o in out]
    for _ in range(warmup):
        fn()
    lat = []
    with ResourceSampler() as rs:
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            fn()
            lat.append((time.perf_counter_ns() - t0) / 1e6)
    return {"model": name, "threads": threads, "backend": backend.info.backend, "provider": backend.info.provider,
            "precision": backend.info.precision, "input_shape": in_shape, "output_shape": out_shape, "dtype": dtype,
            "init_ms": init_ms, "first_inference_ms": first, "warmup": warmup, "runs": runs, **latency_stats(lat),
            "cpu_percent_of_one_core": rs.cpu_percent, "rss_base_mb": base, "rss_after_load_mb": after_load,
            "incremental_mb": after_load - base, "peak_rss_mb": peak_rss_mb(), "peak_incremental_mb": peak_rss_mb() - base,
            "samples_ms": lat}


def bench_vosk(threads, warmup, runs, mode):
    from b_recall.agent.intent_parser import grammar_phrases
    from b_recall.audio.audio_capture import load_wav
    from b_recall.audio.speech_recognition import VoskASR
    from b_recall.benchmarks.common import REPO_ROOT, S, gt

    base = rss_mb()
    asr = VoskASR(S.models_dir / "vosk-model-small-en-in-0.4", mode, grammar_phrases())
    after = rss_mb()
    a, sr = load_wav(REPO_ROOT / gt()["audio_story"]["remember_parking"]["path"])
    t0 = time.perf_counter_ns(); r0 = asr.transcribe(a, sr, mode); first = (time.perf_counter_ns() - t0) / 1e6
    for _ in range(warmup):
        asr.transcribe(a, sr, mode)
    lat, fp, ep, rtf = [], [], [], []
    with ResourceSampler() as rs:
        for _ in range(runs):
            r = asr.transcribe(a, sr, mode)
            lat.append(r.processing_ms); fp.append(r.first_partial_ms or float("nan")); ep.append(r.endpoint_ms); rtf.append(r.rtf)
    return {"model": f"vosk-small-en-in-0.4 ({mode})", "threads": "n/a (Kaldi decoder is single-threaded)",
            "backend": "vosk/kaldi", "provider": "CPU", "precision": "fp32 (Kaldi nnet3)", "input_shape": f"PCM16 mono {asr.sr} Hz",
            "output_shape": "text", "dtype": "int16 PCM", "init_ms": asr.init_ms, "first_inference_ms": first,
            "transcript": r0.text, "audio_s": r0.audio_s, "warmup": warmup, "runs": runs, **latency_stats(lat),
            "rtf_mean": float(np.mean(rtf)), "time_to_first_partial_ms": float(np.nanmean(fp)),
            "endpoint_latency_ms": float(np.mean(ep)), "cpu_percent_of_one_core": rs.cpu_percent, "rss_base_mb": base,
            "rss_after_load_mb": after, "incremental_mb": after - base, "peak_rss_mb": peak_rss_mb(),
            "peak_incremental_mb": peak_rss_mb() - base, "samples_ms": lat}


def bench_piper(threads, warmup, runs):
    from b_recall.audio.speech_synthesis import PiperTTS
    from b_recall.benchmarks.common import S

    base = rss_mb()
    tts = PiperTTS(S.models_dir / "en_US-lessac-medium.onnx")
    after = rss_mb()
    text = "You parked on basement level two, zone C, near bay 047, at 2:35 PM."
    t0 = time.perf_counter_ns(); r0 = tts.synthesize(text, None); first = (time.perf_counter_ns() - t0) / 1e6
    for _ in range(warmup):
        tts.synthesize(text, None)
    lat, ttfa, rtf = [], [], []
    with ResourceSampler() as rs:
        for _ in range(runs):
            r = tts.synthesize(text, None)
            lat.append(r.total_ms); ttfa.append(r.first_audio_ms); rtf.append(r.rtf)
    return {"model": "piper en_US-lessac-medium", "threads": "onnxruntime default (piper-tts does not expose threads)",
            "backend": "piper-tts/onnxruntime", "provider": "CPUExecutionProvider", "precision": "fp32",
            "input_shape": "phoneme ids [1, T]", "output_shape": f"PCM {tts.sr} Hz", "dtype": "int64 ids -> float32 audio",
            "init_ms": tts.init_ms, "first_inference_ms": first, "text_chars": len(text), "audio_s": r0.audio_s,
            "warmup": warmup, "runs": runs, **latency_stats(lat), "rtf_mean": float(np.mean(rtf)),
            "time_to_first_audio_ms": float(np.mean(ttfa)), "cpu_percent_of_one_core": rs.cpu_percent,
            "rss_base_mb": base, "rss_after_load_mb": after, "incremental_mb": after - base, "peak_rss_mb": peak_rss_mb(),
            "peak_incremental_mb": peak_rss_mb() - base, "samples_ms": lat}


def bench_functiongemma(threads, warmup, runs):
    """FunctionGemma-270M Q8_0 via llama.cpp. 'cold' = KV cache cleared before each call (full ~790-token prompt
    evaluated); 'warm' = shared tool-declaration prefix reused from the previous call (only the user turn is evaluated)."""
    from b_recall.agent.llm_parser import FunctionGemmaParser
    from b_recall.benchmarks.common import S

    base = rss_mb()
    p = FunctionGemmaParser(S.models_dir / S.get("agent.functiongemma_model"), threads=threads)
    after = rss_mb()
    texts = ["where did i park my car", "remember my work bottle on the study desk", "is this cheaper than last time",
             "scan the kitchen shelf", "forget my keys"]
    t0 = time.perf_counter_ns(); p.parse(texts[0]); first = (time.perf_counter_ns() - t0) / 1e6
    for i in range(warmup):
        p.parse(texts[i % len(texts)])
    res = {}
    with ResourceSampler() as rs:
        for mode in ("cold", "warm"):
            lat, pe, pt, ge, gt_ = [], [], [], [], []
            for i in range(runs):
                if mode == "cold":
                    p.llm.reset()
                    p.llm._ctx.kv_cache_clear() if hasattr(p.llm._ctx, "kv_cache_clear") else None
                p.parse(texts[i % len(texts)])
                L = p.last
                lat.append(L["total_ms"]); pe.append(L["prompt_eval_ms"]); pt.append(L["prompt_eval_tokens"])
                ge.append(L["gen_ms"]); gt_.append(L["gen_tokens"])
            res[mode] = {**latency_stats(lat), "prompt_eval_ms_mean": float(np.mean(pe)),
                         "prompt_eval_tokens_mean": float(np.mean(pt)), "gen_ms_mean": float(np.mean(ge)),
                         "gen_tokens_mean": float(np.mean(gt_)),
                         "prompt_tokens_per_s": float(np.sum(pt) / max(np.sum(pe), 1e-9) * 1000),
                         "gen_tokens_per_s": float(np.sum(gt_) / max(np.sum(ge), 1e-9) * 1000), "samples_ms": lat}
    import os
    path = S.models_dir / S.get("agent.functiongemma_model")
    return {"model": "functiongemma-270m-it Q8_0 (llama.cpp)", "threads": threads, "backend": "llama-cpp-python 0.3.38",
            "provider": "CPU", "precision": "Q8_0 weights", "input_shape": f"prompt ~{p.last['prompt_tokens']} tokens",
            "output_shape": "function call text", "dtype": "tokens", "init_ms": p.init_ms, "first_inference_ms": first,
            "file_mb": os.path.getsize(path) / 1e6, "warmup": warmup, "runs": runs,
            "mean_ms": res["warm"]["mean_ms"], "median_ms": res["warm"]["median_ms"], "p95_ms": res["warm"]["p95_ms"],
            "cold": res["cold"], "warm": res["warm"], "cpu_percent_of_one_core": rs.cpu_percent, "rss_base_mb": base,
            "rss_after_load_mb": after, "incremental_mb": after - base, "peak_rss_mb": peak_rss_mb(),
            "peak_incremental_mb": peak_rss_mb() - base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    a = ap.parse_args()
    if a.model.startswith("vosk"):
        r = bench_vosk(a.threads, a.warmup, a.runs, "unrestricted" if a.model.endswith("unrestricted") else "restricted")
    elif a.model == "functiongemma":
        r = bench_functiongemma(a.threads, a.warmup, a.runs)
    elif a.model == "piper":
        r = bench_piper(a.threads, a.warmup, a.runs)
    else:
        r = bench_vision(a.model, a.threads, a.warmup, a.runs)
    sys.stdout.write("@@JSON@@" + json.dumps(r, default=str) + "\n")


if __name__ == "__main__":
    main()
