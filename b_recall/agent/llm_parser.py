"""Optional FunctionGemma-270M intent / tool-call parser (llama.cpp, GGUF Q8_0, CPU).

The prompt is rendered with the chat template stored in the GGUF file (FunctionGemma function-declaration format)
and the 15 B Recall tools below. The model's '<start_function_call>call:NAME{arg:<escape>v<escape>}' output is
parsed back into the same Intent structure the rule-based parser returns, so both can be compared and combined.

Modes (agent.intent_parser): rules (default) | functiongemma | hybrid (rules first; FunctionGemma only when the
rules return 'unknown').
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from b_recall.agent.intent_parser import Intent, _clean_obj, location_phrase, parse as rule_parse

SYSTEM = "You are a model that can do function calling with the following functions"


def _tool(name, desc, props=None, required=None):
    params = {"type": "object", "properties": props or {}}
    if required:
        params["required"] = required
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


OBJ = {"object": {"type": "string", "description": "the personal object, e.g. 'work bottle', 'keys', 'wallet'"}}
LOC = {"location": {"type": "string", "description": "where the object is, e.g. 'kitchen shelf', 'study desk'"}}

TOOLS = [
    _tool("remember_parking", "Read the parking sign in front of the user and remember where the car is parked."),
    _tool("recall_parking", "Tell the user where they parked their car."),
    _tool("verify_parking", "Check whether the parking spot in front of the user is where they parked."),
    _tool("clear_parking", "Delete the saved parking location."),
    _tool("register_object", "Remember a personal object in front of the user, optionally with its location.",
          {**OBJ, **LOC}, ["object"]),
    _tool("recognize_object", "Check whether the object in front of the user is the named personal object.", OBJ, ["object"]),
    _tool("recall_object", "Tell the user where a personal object was last left or seen.", OBJ, ["object"]),
    _tool("last_seen_object", "Tell the user when a personal object was last seen.", OBJ, ["object"]),
    _tool("scan_scene", "Look at the current scene and update the locations of known objects.", LOC),
    _tool("remember_product_price", "Read the price label in front of the user and remember the product price."),
    _tool("compare_product_price", "Read the price label and compare it with the remembered price (cheaper or more expensive)."),
    _tool("list_memories", "List the objects that are remembered."),
    _tool("forget_memory", "Delete a remembered object.", OBJ, ["object"]),
    _tool("confirm", "The user says yes / confirms the pending question."),
    _tool("cancel", "The user says no / cancels the pending question."),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}
CALL_RE = re.compile(r"call:(?P<name>[a-zA-Z_]+)\{(?P<args>.*?)\}\s*(?:<end_function_call>|$)", re.S)
ARG_RE = re.compile(r"(?P<k>[a-zA-Z_]+):(?:<escape>(?P<v>.*?)<escape>|(?P<raw>[^,}]*))", re.S)


class FunctionGemmaParser:
    model_id = "google/functiongemma-270m-it (GGUF Q8_0, ggml-org/functiongemma-270m-it-GGUF)"

    def __init__(self, model_path: str | Path, threads: int = 4, n_ctx: int = 4096):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from llama_cpp import Llama

        t0 = time.perf_counter_ns()
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=threads, n_threads_batch=threads,
                         verbose=False, logits_all=False)
        self.init_ms = (time.perf_counter_ns() - t0) / 1e6
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
        self.template = env.from_string(self.llm.metadata["tokenizer.chat_template"])
        self.last: dict = {}

    def prompt(self, text: str) -> str:
        p = self.template.render(messages=[{"role": "developer", "content": SYSTEM}, {"role": "user", "content": text}],
                                 tools=TOOLS, add_generation_prompt=True, bos_token="")
        return p

    def raw(self, text: str, max_tokens: int = 48) -> tuple[str, dict]:
        prompt = self.prompt(text)
        toks = self.llm.tokenize(prompt.encode(), add_bos=True, special=True)
        import llama_cpp

        llama_cpp.llama_perf_context_reset(self.llm._ctx.ctx)
        t0 = time.perf_counter_ns()
        out = self.llm.create_completion(prompt=toks, max_tokens=max_tokens, temperature=0.0, top_k=1,
                                         stop=["<end_function_call>", "<end_of_turn>", "<start_function_response>"])
        total = (time.perf_counter_ns() - t0) / 1e6
        pc = llama_cpp.llama_perf_context(self.llm._ctx.ctx)
        info = {"prompt_tokens": len(toks), "completion_tokens": out["usage"]["completion_tokens"], "total_ms": total,
                "prompt_eval_ms": pc.t_p_eval_ms, "prompt_eval_tokens": pc.n_p_eval,   # tokens actually evaluated
                "gen_ms": pc.t_eval_ms, "gen_tokens": pc.n_eval}                       # (prefix-cache hits excluded)
        return out["choices"][0]["text"], info

    def parse(self, text: str) -> Intent:
        t = re.sub(r"\s+", " ", text.strip())
        if not t:
            return Intent("unknown", {}, 0.0, "llm_empty")
        out, info = self.raw(t)
        self.last = {"output": out, **info}
        m = CALL_RE.search(out)
        if not m or m.group("name") not in TOOL_NAMES:
            return Intent("unknown", {}, 0.0, "llm_no_call")
        ent: dict = {}
        for a in ARG_RE.finditer(m.group("args")):
            v = (a.group("v") if a.group("v") is not None else a.group("raw") or "").strip()
            if not v:
                continue
            if a.group("k") == "object":
                ent["object"] = _clean_obj(v)
            elif a.group("k") == "location":
                ent["location"] = location_phrase(None, "the", re.sub(r"^(?:on|in|at|near|under|inside)\s+", "", _clean_obj(v)))
        name = m.group("name")
        if name in ("recall_object", "recognize_object", "last_seen_object", "forget_memory", "register_object") and "object" not in ent:
            ent["object"] = ""
        return Intent(name, ent, 0.9, "functiongemma")


class HybridParser:
    """Rules first; FunctionGemma only when the rule-based parser returns 'unknown'."""

    def __init__(self, llm):
        """llm: a FunctionGemmaParser, or a zero-argument factory so the model is only loaded on the first fallback."""
        self._llm = llm
        self.llm_calls = 0

    @property
    def llm(self) -> FunctionGemmaParser:
        if callable(self._llm) and not isinstance(self._llm, FunctionGemmaParser):
            self._llm = self._llm()
        return self._llm

    def parse(self, text: str) -> Intent:
        it = rule_parse(text)
        if it.name != "unknown":
            return it
        self.llm_calls += 1
        r = self.llm.parse(text)
        r.rule = "hybrid:" + r.rule
        return r
