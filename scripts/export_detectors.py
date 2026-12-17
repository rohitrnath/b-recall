"""Export alternative detectors to ONNX for ONNX Runtime CPU (run with the export venv: torch + ultralytics + transformers).

    venv-export/bin/python scripts/export_detectors.py [names...]

Ultralytics (AGPL-3.0): yolo26n / yolo26s (end-to-end, NMS-free head), yolo11n (needs NMS), rtdetr-l (NMS-free).
Hugging Face transformers (Apache-2.0): D-FINE-N (ustc-community/dfine-nano-coco), RT-DETRv2-S (PekingU/rtdetr_v2_r18vd).
Writes models/detectors/<name>.onnx and models/detectors/export_info.json (sources, sha256 of the source weights, params).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "detectors"
OUT.mkdir(parents=True, exist_ok=True)
INFO = OUT / "export_info.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ultra(name, end2end):
    from ultralytics import RTDETR, YOLO
    import ultralytics

    src = OUT / f"{name}.pt"
    cls = RTDETR if name.startswith("rtdetr") else YOLO
    m = cls(str(src) if src.exists() else f"{name}.pt")
    if not src.exists() and Path(f"{name}.pt").exists():
        shutil.move(f"{name}.pt", src)
        m = cls(str(src))
    nparams = sum(p.numel() for p in m.model.parameters())
    kw = dict(format="onnx", opset=17, imgsz=640, simplify=True, dynamic=False, batch=1)
    if end2end is not None:
        kw["nms"] = False
    f = m.export(**kw)
    dst = OUT / f"{name}.onnx"
    shutil.move(f, dst)
    return {"source": f"Ultralytics {ultralytics.__version__} asset {name}.pt (github.com/ultralytics/assets releases)",
            "license": "AGPL-3.0 (Ultralytics; commercial licence needed for closed-source use)",
            "weights_sha256": sha(src), "params": int(nparams), "onnx": dst.name, "onnx_mb": round(dst.stat().st_size / 1e6, 2)}


def hf(name, repo, size=640):
    import torch
    from transformers import AutoModelForObjectDetection

    model = AutoModelForObjectDetection.from_pretrained(repo).eval()
    nparams = sum(p.numel() for p in model.parameters())

    class W(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values=pixel_values)
            return o.logits, o.pred_boxes

    x = torch.rand(1, 3, size, size)
    dst = OUT / f"{name}.onnx"
    with torch.no_grad():
        ref = W(model)(x)
    torch.onnx.export(W(model), (x,), str(dst), input_names=["pixel_values"], output_names=["logits", "pred_boxes"],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    lo, bo = s.run(None, {"pixel_values": x.numpy()})
    diff = float(max(abs(lo - ref[0].numpy()).max(), abs(bo - ref[1].numpy()).max()))
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    (OUT / f"{name}.labels.json").write_text(json.dumps(id2label))
    return {"source": f"huggingface.co/{repo} (transformers {__import__('transformers').__version__})", "license": "Apache-2.0",
            "params": int(nparams), "onnx": dst.name, "onnx_mb": round(dst.stat().st_size / 1e6, 2),
            "parity_max_abs_diff": diff, "num_labels": len(id2label)}


JOBS = {
    "yolo26n": lambda: ultra("yolo26n", True),
    "yolo26s": lambda: ultra("yolo26s", True),
    "yolo11n": lambda: ultra("yolo11n", None),
    "rtdetr-l": lambda: ultra("rtdetr-l", None),
    "dfine-n": lambda: hf("dfine-n", "ustc-community/dfine-nano-coco"),
    "rtdetrv2-s": lambda: hf("rtdetrv2-s", "PekingU/rtdetr_v2_r18vd"),
}

if __name__ == "__main__":
    info = json.loads(INFO.read_text()) if INFO.exists() else {}
    for n in (sys.argv[1:] or list(JOBS)):
        try:
            info[n] = JOBS[n]()
            print("OK", n, info[n])
        except Exception as e:  # report, never hide
            info[n] = {"error": repr(e)[:500]}
            print("FAILED", n, repr(e)[:500])
        INFO.write_text(json.dumps(info, indent=1))
