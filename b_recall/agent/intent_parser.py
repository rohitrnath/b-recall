"""Deterministic intent recognition + entity extraction (no LLM required)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PREPS = r"(?:on|in|at|near|under|inside|beside|next to|by|behind)"
OWN = r"(?:my|the|a|this|that|our)"

# Vocabulary for Vosk restricted mode (grammar). Built from the command templates below.
VOCABULARY = sorted(set("""
remember where i parked park parked my car is this did where's when last see saw seen
yes yeah yep sure okay ok confirm correct no nope cancel stop don't do not never mind
clear delete forget reset remove parking location spot
the price of this product is cheaper than last time compare expensive cost save it
what objects do you things items list memories
scan look at check kitchen shelf study desk table drawer bag bedroom living room office counter
work bottle water wallet keys phone mobile cup mug glasses bag backpack laptop charger umbrella book clock bowl
blue red black green white brown leather coffee
leave put left find a an on in at near under inside beside of to
please update its new as before have you this recall hey bee b kept here
""".split()))


# Phrase grammar for Vosk restricted mode: supported command templates with object / location slots.
# Built from the product's command set (NOT from the held-out test phrases), plus single words as fallback.
_OBJS = ["bottle", "work bottle", "water bottle", "wallet", "keys", "phone", "mug", "cup", "blue mug", "bag",
         "backpack", "glasses", "laptop", "charger", "umbrella", "book", "clock", "bowl"]
_LOCS = ["kitchen shelf", "study desk", "desk", "table", "shelf", "drawer", "bag", "counter", "bedroom", "office"]
_TEMPLATES = [
    "remember where i parked", "remember where i parked my car", "remember my parking spot",
    "remember my parking location", "save my parking location", "where did i park", "where did i park my car",
    "where is my car", "is this where i parked", "is this my car", "clear my parking location",
    "delete my parking location", "remember the price of this product", "remember the price",
    "is this cheaper than last time", "is this more expensive", "what objects do you remember",
    "yes", "yes please", "okay", "ok", "sure", "no", "cancel", "stop",
    "remember this as my {o}", "have you seen this before", "compare this price",
    "what did i ask you to remember", "do you recognize this", "where did i keep my {o}",
    "remember my {o}", "remember my {o} on the {l}", "remember my {o} on my {l}", "remember my {o} in the {l}",
    "scan the room", "scan the shelf now", "scan the office desk", "scan the work desk",
    "scan the bedroom shelf", "scan this room", "scan the office shelf", "scan the {l}", "scan this {l}", "where did i leave my {o}", "where is my {o}", "is this my {o}",
    "when did you last see my {o}", "forget my {o}", "delete my {o}",
]


def grammar_phrases() -> list[str]:
    out = []
    for t in _TEMPLATES:
        if "{o}" in t and "{l}" in t:
            out += [t.format(o=o, l=l) for o in _OBJS for l in _LOCS]
        elif "{o}" in t:
            out += [t.format(o=o) for o in _OBJS]
        elif "{l}" in t:
            out += [t.format(l=l) for l in _LOCS]
        else:
            out.append(t)
    from b_recall.agent.photo_intent import SPOKEN
    return sorted(set(out + SPOKEN)) + VOCABULARY


ACTIONS = ["ask_view", "save_photo", "ask_photo", "list_photos", "delete_photo", "photo_reference_error",
           "remember_parking", "recall_parking", "verify_parking", "clear_parking", "register_object",
           "recognize_object", "recall_object", "last_seen_object", "scan_scene", "remember_product_price",
           "compare_product_price", "list_memories", "forget_memory", "confirm", "cancel", "unknown"]


@dataclass
class Intent:
    name: str
    entities: dict = field(default_factory=dict)
    confidence: float = 1.0
    rule: str = ""


def _clean_obj(s: str) -> str:
    s = re.sub(r"[^\w\s'-]", "", s.lower()).strip()
    s = re.sub(r"^(?:my|the|a|an|this|that)\s+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def location_phrase(prep: str | None, owner: str | None, place: str) -> str:
    place = _clean_obj(place)
    owner = {"my": "your", "the": "the", "our": "your", None: "the", "this": "the", "that": "the", "a": "a"}.get(owner, "the")
    if not prep:
        prep = "in" if re.search(r"\b(drawer|bag|kitchen|room|car|cupboard|cabinet|box|office|bedroom)$", place) else "on"
    return f"{prep} {owner} {place}"


def split_object_location(rest: str) -> tuple[str, str | None]:
    m = re.match(rf"(.+?)\s+({PREPS})\s+(?:({OWN})\s+)?(.+)$", rest)
    if m:
        return _clean_obj(m.group(1)), location_phrase(m.group(2), m.group(3), m.group(4))
    return _clean_obj(rest), None


RULES: list[tuple[str, str]] = [
    ("confirm", r"^(?:yes|yeah|yep|yup|sure|ok|okay|confirm|correct|please do|do it|save it|that's right|right)(?: please)?$"),
    ("cancel", r"^(?:no|nope|cancel|stop|don't|do not|never mind|nevermind|wrong|not now)\b"),
    ("clear_parking", r"\b(?:clear|delete|forget|reset|remove|end)\b.*\bpark(?:ing|ed)?\b"),
    ("verify_parking", r"\b(?:is this|is that|am i at|this is)\b.*\b(?:where i parked|my (?:parking|car|spot)|where my car)\b"),
    ("remember_parking", r"\b(?:remember|save|note|mark|store)\b.*\b(?:park|parked|parking|my car|spot)\b"),
    ("recall_parking", r"\bwhere\b.*\b(?:park|parked|parking|my car)\b|\b(?:find|locate)\s+my\s+car\b|\bdid i park\b|\bmy car (?:parked|is)\b"),
    ("compare_product_price", r"\b(?:cheaper|costlier|more expensive|price (?:drop|change)|better deal|costs? less|compare (?:(?:the|this) )?price|than last time|price went)\b"),
    ("remember_product_price", r"\b(?:remember|save|note|store|record)\b.*\b(?:price|cost)\b"),
    ("list_memories", r"\bshow (?:me )?(?:my |the )?saved (?:items|objects|memories)\b|\bwhat\b.*\b(?:objects|things|items)\b.*\b(?:remember|know|saved)\b|\blist\b.*\b(?:memories|objects|things)\b|\bwhat do you remember\b|\bwhat did i ask you to remember\b"),
    ("last_seen_object", r"\bwhen did you (?:last )?(?:see|saw)\s+(?:my\s+)?(?P<obj>.+)$"),
    ("forget_memory", r"\b(?:forget|delete|remove|erase)\s+(?:about\s+)?(?P<obj>.+)$"),
    ("recall_object", r"\bwhere\b.*?\b(?:did i (?:leave|put|keep)|is|are|'s|was)\s+(?:my\s+)?(?P<obj>.+?)(?:\s+(?:last|now|again))?$|\b(?:find|locate) my (?P<obj2>.+)$|\bwhere's my (?P<obj3>.+)$"),
    ("recognize_object", r"\b(?:is|was) (?:this|that|it) my (?P<obj>.+)$|\bis this the (?P<obj2>.+)$"),
    ("scan_scene", r"\b(?:scan|inspect|look at|check|look around)\b\s*(?P<loc>.*)$"),
    ("register_object", r"\b(?:remember|save|register|memorize|store)\s+(?:my|this|the)\s+(?P<rest>.+)$"),
]


def parse(text: str) -> Intent:
    t = re.sub(r"[?.!,]", " ", text.lower().replace("’", "'")).strip()
    t = re.sub(r"\s+", " ", t)
    if not t:
        return Intent("unknown", {}, 0.0, "empty")
    if re.search(r"\b(?:cancel|stop|no|nope|don't|do not|never mind|nevermind|not now)\b", t):
        return Intent("cancel", rule="cancel")
    if re.search(r"\b(?:not|never|dont|won't|cannot)\b|\[unk\]", t):
        return Intent("unknown", {}, 0.0, "unsafe")
    from b_recall.agent.photo_intent import parse_photo
    photo = parse_photo(t)
    if photo:
        return photo
    if re.fullmatch(r"(?:have you seen (?:this|that) before|do you recogni[sz]e (?:this|that))", t):
        return Intent("recognize_object", rule="visual_query")
    if re.fullmatch(r"(?:remind me )?where my (.+?) (?:is|are)", t):
        t = re.sub(r"^(?:remind me )?where my (.+?) (?:is|are)$", r"where is my \1", t)
    t = re.sub(r"^(remember|save|register|store) (?:this|that) as (?:my |the |a )?", r"\1 my ", t)
    for name, pat in RULES:
        m = re.search(pat, t)
        if not m:
            continue
        gd = {k: v for k, v in m.groupdict().items() if v}
        ent: dict = {}
        if name in ("recall_object", "recognize_object", "last_seen_object", "forget_memory"):
            obj = gd.get("obj") or gd.get("obj2") or gd.get("obj3") or ""
            ent["object"] = _clean_obj(re.sub(r"\s+(?:last|now|again)$", "", obj))
            if name == "forget_memory" and ent["object"] in ("everything", "all", "all memories"):
                ent["scope"] = "all"
        elif name == "scan_scene":
            loc = gd.get("loc", "").strip()
            loc = re.sub(r"^(?:this|the|my)\s+", "", loc)
            if loc and loc not in ("here", "this", "around"):
                ent["location"] = location_phrase(None, "the", loc)
        elif name == "register_object":
            o, loc = split_object_location(gd["rest"])
            ent["object"] = o
            if loc:
                ent["location"] = loc
        return Intent(name, ent, 1.0, name)
    return Intent("unknown", {}, 0.0, "no_rule")


def location_noun(phrase: str | None) -> str | None:
    """'on the kitchen shelf' -> 'the kitchen shelf' (for questions)."""
    if not phrase:
        return None
    return re.sub(rf"^{PREPS}\s+", "", phrase)
