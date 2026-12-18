"""Object memory: target selection, multi-reference matching with threshold + margin."""
from __future__ import annotations

from dataclasses import dataclass

# spoken noun -> COCO classes that may represent it (None => not a COCO class: use guided centre crop)
NOUN_TO_COCO = {
    "bottle": ["bottle"], "flask": ["bottle"], "cup": ["cup"], "mug": ["cup"], "glass": ["wine glass", "cup"],
    "phone": ["cell phone"], "mobile": ["cell phone"], "smartphone": ["cell phone"],
    "bag": ["handbag", "backpack", "suitcase"], "backpack": ["backpack"], "handbag": ["handbag"],
    "suitcase": ["suitcase"], "laptop": ["laptop"], "book": ["book"], "remote": ["remote"],
    "umbrella": ["umbrella"], "scissors": ["scissors"], "keyboard": ["keyboard"], "mouse": ["mouse"],
    "clock": ["clock"], "vase": ["vase"], "teddy": ["teddy bear"], "bowl": ["bowl"],
    "wallet": None, "purse": ["handbag"], "keys": None, "key": None, "glasses": None, "watch": None,
    "charger": None, "headphones": None, "earbuds": None, "card": None, "toy": None,
}


def coco_classes_for(name: str) -> list[str] | None:
    words = name.lower().split()
    for w in reversed(words):
        w2 = w[:-1] if w.endswith("s") and w[:-1] in NOUN_TO_COCO else w
        if w2 in NOUN_TO_COCO:
            return NOUN_TO_COCO[w2]
    return None


def category_of(name: str) -> str:
    words = name.lower().split()
    for w in reversed(words):
        if w in NOUN_TO_COCO:
            return w
    return words[-1] if words else "object"


def select_target(dets, name: str, img_shape, ignore: set[str]):
    """Pick the detection that matches the spoken object; else the most central large object."""
    H, W = img_shape[:2]
    classes = coco_classes_for(name)
    pool = [d for d in dets if d.label not in ignore or d.label in (classes or [])]
    if classes:
        same = [d for d in pool if d.label in classes]
        if same:
            return max(same, key=lambda d: d.score * (d.area ** 0.25)), "detector:class_match"
    if pool:
        # unknown/non-COCO noun: only trust a detection that sits in the centre of the view
        def centrality(d):
            cx, cy = (d.box[0] + d.box[2]) / 2 / W, (d.box[1] + d.box[3]) / 2 / H
            return 1 - ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
        best = max(pool, key=lambda d: centrality(d) * d.score)
        if centrality(best) > 0.8:
            return best, "detector:central_object" + ("(class_mismatch:" + best.label + ")" if classes else "")
    return None, "no_detection"


@dataclass
class MatchDecision:
    object_id: int | None
    best: float
    second: float
    margin: float
    status: str        # match | ambiguous | unknown | empty


def decide(owner_scores: dict[int, float], min_sim: float, margin: float) -> MatchDecision:
    if not owner_scores:
        return MatchDecision(None, 0.0, 0.0, 0.0, "empty")
    ranked = sorted(owner_scores.items(), key=lambda kv: -kv[1])
    best_id, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    m = best - second
    if best < min_sim:
        return MatchDecision(None, best, second, m, "unknown")
    if len(ranked) > 1 and m < margin:
        return MatchDecision(None, best, second, m, "ambiguous")
    return MatchDecision(best_id, best, second, m, "match")
