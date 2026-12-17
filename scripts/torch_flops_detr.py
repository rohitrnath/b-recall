"""FLOPs of the transformers DETR-family detectors with torch.utils.flop_counter (export venv). ONNX shape inference
cannot resolve their deformable-attention graphs, so their ONNX MAC count is incomplete."""
import json, sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoModelForObjectDetection

out = {}
for name, repo in (("dfine-n", "ustc-community/dfine-nano-coco"), ("rtdetrv2-s", "PekingU/rtdetr_v2_r18vd")):
    m = AutoModelForObjectDetection.from_pretrained(repo).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(pixel_values=torch.rand(1, 3, 640, 640))
    out[name] = {"flops": int(fc.get_total_flops()), "gflops": round(fc.get_total_flops() / 1e9, 2),
                 "method": "torch.utils.flop_counter (counts matmul/conv/bmm; FLOPs = 2 x MACs), 640x640"}
    print(name, out[name])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
