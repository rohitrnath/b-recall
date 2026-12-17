"""Export TinyCLIP (wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) vision and text towers to ONNX (FP32, opset 17).

Run with the export-only venv (torch + transformers), NOT needed at inference:
    venv-export/bin/python scripts/export_tinyclip.py
Inputs : models/tinyclip_src/{config.json, model.safetensors, tokenizer.json}  (downloaded by 'python -m b_recall setup --optional')
Outputs: models/tinyclip/tinyclip_vision.onnx  pixel_values [1,3,224,224] float32 -> image_embeds [1,512] (L2-normalised)
         models/tinyclip/tinyclip_text.onnx    input_ids [1,77] int64, attention_mask [1,77] int64 -> text_embeds [1,512] (L2-normalised)
A parity check against PyTorch is printed (max abs diff).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "models" / "tinyclip_src"
OUT = ROOT / "models" / "tinyclip"
OUT.mkdir(parents=True, exist_ok=True)

model = CLIPModel.from_pretrained(str(SRC)).eval()


class Vision(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, pixel_values):
        v = self.m.get_image_features(pixel_values=pixel_values)
        v = v if isinstance(v, torch.Tensor) else v.pooler_output
        return v / v.norm(dim=-1, keepdim=True)


class Text(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, input_ids, attention_mask):
        t = self.m.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        t = t if isinstance(t, torch.Tensor) else t.pooler_output
        return t / t.norm(dim=-1, keepdim=True)


px = torch.randn(1, 3, 224, 224)
ids = torch.zeros(1, 77, dtype=torch.long); ids[0, :4] = torch.tensor([49406, 1929, 3805, 49407])
am = torch.zeros(1, 77, dtype=torch.long); am[0, :4] = 1
with torch.no_grad():
    torch.onnx.export(Vision(model), (px,), str(OUT / "tinyclip_vision.onnx"), input_names=["pixel_values"],
                      output_names=["image_embeds"], opset_version=17, dynamo=False)
    torch.onnx.export(Text(model), (ids, am), str(OUT / "tinyclip_text.onnx"), input_names=["input_ids", "attention_mask"],
                      output_names=["text_embeds"], opset_version=17, dynamo=False)
    ref_v = Vision(model)(px).numpy(); ref_t = Text(model)(ids, am).numpy()

import onnxruntime as ort  # noqa: E402

sv = ort.InferenceSession(str(OUT / "tinyclip_vision.onnx"), providers=["CPUExecutionProvider"])
st = ort.InferenceSession(str(OUT / "tinyclip_text.onnx"), providers=["CPUExecutionProvider"])
dv = np.abs(sv.run(None, {"pixel_values": px.numpy()})[0] - ref_v).max()
dt = np.abs(st.run(None, {"input_ids": ids.numpy(), "attention_mask": am.numpy()})[0] - ref_t).max()
shutil.copy(SRC / "tokenizer.json", OUT / "tokenizer.json")
shutil.copy(SRC / "preprocessor_config.json", OUT / "preprocessor_config.json")
info = {"source": "wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M", "parity_max_abs_diff_vision": float(dv),
        "parity_max_abs_diff_text": float(dt), "torch": torch.__version__,
        "vision_params": sum(p.numel() for p in model.vision_model.parameters()) + model.visual_projection.weight.numel(),
        "text_params": sum(p.numel() for p in model.text_model.parameters()) + model.text_projection.weight.numel()}
(OUT / "export_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
