"""Optional local Qwen3.5 command classification. No generated arguments or tool execution."""
from __future__ import annotations

import http.client
import json
import re
from dataclasses import replace

from b_recall.agent import intent_parser as rules

# The one-token grammar is enforced at decoding and checked again on the client.
LABELS = {
    "A": ("remember_parking", "save car parking spot"),
    "B": ("recall_parking", "find parked car or parking location"),
    "C": ("verify_parking", "check if this is my parking spot"),
    "D": ("register_object", "save an object and its location"),
    "E": ("recall_object", "find a personal item, where is it"),
    "F": ("recognize_object", "identify this object visually, is it mine"),
    "G": ("last_seen_object", "when an item was last seen"),
    "H": ("scan_scene", "look around for saved items"),
    "I": ("remember_product_price", "store a product price"),
    "J": ("compare_product_price", "compare prices or check for a discount"),
    "K": ("list_memories", "list saved memories or items"),
    "X": ("unknown", "unrelated, unclear or unsupported"),
}
PROMPT = ("Classify the spoken request for a visual memory assistant. Answer with one uppercase letter. "
          "Use X for anything unrelated.\n" + "\n".join(f"{key} {desc}" for key, (_, desc) in LABELS.items())
          + "\nExamples: 'spot where I left my bike' -> E. 'what day is it' -> X. "
            "'cheaper than before' -> J. 'keep this hat in memory' -> D. 'which floor is my car on' -> B.")
PROTECTED = {"cancel", "confirm", "forget_memory", "clear_parking"}
# A model-only prediction must have explicit evidence before the camera can open.
CAMERA_CUES = {
    "remember_parking": r"\b(?:save|record|memorize|log|store|remember|mark|note)\b.*\b(?:car|parking|parked|spot)\b",
    "verify_parking": r"\b(?:here|this|right|correct)\b.*\b(?:car|parking|parked|spot|bay)\b",
    "register_object": r"\b(?:remember|store|save|record|log|memorize|register|note)\b",
    "recognize_object": r"\b(?:recogni[sz]e|identify|seen this|is this mine|belongs to me)\b",
    "scan_scene": r"\b(?:scan|look around|look for|search|inspect)\b",
    "remember_product_price": r"\b(?:save|record|log|remember|store|note)\b.*\b(?:cost|price|tag)\b",
    "compare_product_price": r"\b(?:price|prices|cheaper|deal|compare|discount|cost|bargain|expensive|less)\b",
}


def grounded(name, text, base):
    """Bind only explicit spans from the request. Unknown entities never come from Qwen."""
    if base.name == name:
        return replace(base, rule="qwen35")
    if name == "unknown":
        return rules.Intent("unknown", {}, 0.0, "qwen35")
    t = " ".join(re.sub(r"[?.!,]", "", text.lower()).split())
    if name in CAMERA_CUES and not re.search(CAMERA_CUES[name], t):
        return None
    if name in ("recall_parking", "list_memories"):
        cue = r"\b(?:park\w*|car|vehicle|bay)\b" if name == "recall_parking" else r"\b(?:items|objects|memories|saved|remember|stored|things)\b"
        if not re.search(cue, t):
            return None
    entities = {}
    if name in ("register_object", "recall_object", "last_seen_object", "recognize_object"):
        match = re.search(r"\bmy ([\w '-]{1,80})$", t)
        if match:
            obj, loc = rules.split_object_location(match[1])
            obj = re.sub(r" (?:is|are|went|was|now|last|again|please)$", "", obj)
            if not obj or len(obj.split()) > 5 or obj in {"car", "parking", "parking spot"}:
                return None
            entities["object"] = obj
            if loc and name == "register_object":
                entities["location"] = loc
        elif name != "recognize_object":
            return None
    if name == "scan_scene":
        match = re.search(r"\b(?:inspect|search|scan|look around) (?:the |my |this )?([a-z ]+)$", t)
        if match and not re.search(r"\b(?:for|here|around)\b", match[1]):
            entities["location"] = rules.location_phrase(None, "the", match[1])
    return rules.Intent(name, entities, rule="qwen35")


class QwenRouter:
    def __init__(self, rules_first=True, port=18085, timeout_s=2.0):
        self.rules_first, self.port, self.timeout = rules_first, int(port), float(timeout_s)
        if not (1 <= self.port <= 65535 and 0 < self.timeout <= 120):
            raise ValueError("Invalid router port or timeout")

    def classify(self, text):
        data = {"model": "qwen35-router", "messages": [{"role": "system", "content": PROMPT},
                {"role": "user", "content": text}], "temperature": 0, "seed": 42, "max_tokens": 1,
                "grammar": "root ::= [" + "".join(LABELS) + "]",
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True}
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(data), {"Content-Type": "application/json"})
            res = conn.getresponse()
            if res.status != 200:
                raise ValueError("router unavailable")
            body = json.loads(res.read(16384))
            if body.get("model") != "qwen35-router":
                raise ValueError("wrong local server alias")
            label = body["choices"][0]["message"]["content"]
            return LABELS[label][0]
        finally:
            conn.close()

    def parse(self, text):
        self.proposal = None
        base = rules.parse(text)
        if (base.name in PROTECTED or base.rule in {"empty", "unsafe", "photo"} or len(text) > 240
                or (self.rules_first and base.name != "unknown")):
            return base
        try:
            name = self.classify(text)
            self.proposal = name
            result = grounded(name, text, base)
            # A conflicting model prediction cannot activate a different camera tool.
            if (name in CAMERA_CUES or name == "unknown") and base.name not in ("unknown", name):
                result = None
            if result is not None:
                return result
            reason = "ungrounded"
        except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException):
            reason = "unavailable"
        return replace(base, rule="qwen35:fallback:" + reason)
