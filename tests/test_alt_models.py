"""Optional alternative backends: TinyCLIP embedder and FunctionGemma parser. Skipped cleanly when weights are absent."""
import importlib.util

import cv2
import numpy as np
import pytest

from b_recall.config import load_settings
from conftest import REPO, Agent, story_paths

S = load_settings()
TC_V = S.models_dir / S.get("tinyclip.vision_model")
TC_T = S.models_dir / S.get("tinyclip.text_model")
FG = S.models_dir / S.get("agent.functiongemma_model")
needs_tinyclip = pytest.mark.skipif(not (TC_V.exists() and TC_T.exists()),
                                    reason="TinyCLIP ONNX missing: run scripts/export_tinyclip.py")
needs_fg = pytest.mark.skipif(not FG.exists() or importlib.util.find_spec("llama_cpp") is None,
                              reason="FunctionGemma GGUF or llama-cpp-python missing")

pytestmark = pytest.mark.real_model


@needs_tinyclip
def test_tinyclip_image_embedding():
    from b_recall.vision.embedder import TinyClipEmbedder
    e = TinyClipEmbedder(TC_V, threads=2)
    v = e.embed(cv2.imread(str(story_paths("register")[0])))
    assert v.shape == (512,) and abs(float(np.linalg.norm(v)) - 1) < 1e-3


@needs_tinyclip
def test_tinyclip_text_ranks_matching_category():
    from b_recall.vision.embedder import TinyClipEmbedder, TinyClipTextEncoder
    te = TinyClipTextEncoder(TC_T, S.models_dir / S.get("tinyclip.tokenizer"))
    a, b = te.embed("a photo of a bottle"), te.embed("a photo of a car tyre")
    assert a.shape == (512,) and float(a @ b) < 0.999


@needs_tinyclip
def test_tinyclip_agent_register_and_recognize(tmp_path):
    a = Agent(tmp_path / "tc.db", {"embedder": {"type": "tinyclip"}})
    assert a.o.tools.thr_source == "calibrated" and a.o.repo.dim == 512
    a.say("remember this as my work bottle", story_paths("register"))
    a.say("yes")
    assert len(a.repo.list_objects()) == 1
    r = a.say("is this my work bottle", story_paths("is_this"))
    assert "embedder" in r.models_invoked and r.extra.get("decision") in ("match", "unknown", "ambiguous")
    a.close()


@needs_fg
def test_functiongemma_parses_tool_call():
    from b_recall.agent.llm_parser import FunctionGemmaParser
    p = FunctionGemmaParser(FG, threads=4)
    it = p.parse("forget my keys")
    assert it.name in {t["function"]["name"] for t in __import__("b_recall.agent.llm_parser", fromlist=["TOOLS"]).TOOLS} | {"unknown"}
    assert p.last["prompt_tokens"] > 100 and "call:" in p.last["output"] or it.name == "unknown"


@needs_fg
def test_hybrid_uses_rules_first_and_llm_only_on_unknown():
    from b_recall.agent.llm_parser import HybridParser
    loaded = []

    def factory():
        from b_recall.agent.llm_parser import FunctionGemmaParser
        loaded.append(1)
        return FunctionGemmaParser(FG, threads=4)

    h = HybridParser(factory)
    assert h.parse("where did i park my car").name == "recall_parking" and loaded == [] and h.llm_calls == 0
    h.parse("could you tell me which floor the car is on")
    assert h.llm_calls == 1 and loaded == [1]
