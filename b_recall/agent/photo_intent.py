"""Explicit capture and read-only references to the user's saved photos."""
import re

PHOTO = r"(?:photo(?:graph)?|image|picture|snapshot)"
PLATE = r"\b(?:(?:vehicle|car|bike|truck|registration|plate|licen[cs]e) (?:registration )?(?:number|plate)|number plate|license tag)\b"
VIEW_SPOKEN = [
    "what do you see", "what can you see", "what you see", "what objects can you see",
    "what is in front of me", "describe this scene", "what color is this bottle",
    "read this text", "look now", "what was the vehicle number in the last photo",
]
SPOKEN = [
    "capture an image", "take a photo", "remember this photo", "save this picture", "list my photos",
    "what was the vehicle number in the image you captured", "what is the number plate in the last photo",
    "what was the vehicle number", "read the text in the last photo", "what is in this photo",
    "what objects are in the last photo", "what color was the car", "delete the last photo",
    "what is in the previous image", "what color is the bottle in the photo", "when was this photo taken",
]


def parse_photo(t):
    from b_recall.agent.intent_parser import Intent

    def make(action, **slots):
        return Intent(action, slots, rule="photo")

    t = re.sub(r"^(?:(?:could|can|would) you |please )+", "", t)
    t = re.sub(r" please$", "", t)
    # Explicit photo references take precedence over even a "look now" prefix.
    if not re.search(rf"\b{PHOTO}s?\b", t):
        live = re.fullmatch(r"(?:look now|live view|look here) (.+)", t)
        question = live[1] if live else t
        objects = re.fullmatch(r"what (?:(?:do|can) )?you see(?: right now)?|what is in front of me|"
                               r"what objects (?:are here|can you see)", question)
        if live or objects or re.fullmatch(r"describe (?:this|the) (?:scene|view)|"
                                           r"what colou?r is this(?: .+)?|read (?:this|the) text", t):
            if re.search(PLATE, question):
                kind = "plate"
            elif re.search(r"\b(?:read|text|written|transcribe)\b", question):
                kind = "text"
            elif objects or re.fullmatch(r"(?:what|which|list) (?:the )?(?:objects|items|things).*", question):
                kind = "objects"
            else:
                kind = "visual"
            return make("ask_view", kind=kind, question=question)
    capture = re.fullmatch(rf"(?:take|capture|save|remember|store|snap) (?:a |an |this |the )?{PHOTO}"
                           r"(?: of .+?| (?:called|named|as) ([\w -]{1,48}))?", t)
    if capture:
        return make("save_photo", label=(capture[1] or "").strip())
    if re.fullmatch(rf"(?:list|show|list all|show me)(?: my| the)?(?: saved)? {PHOTO}s", t):
        return make("list_photos")
    if re.search(r"\b(?:delete|remove|clear|forget|erase)\b", t) and re.search(rf"\b{PHOTO}s\b", t):
        return make("photo_reference_error")
    ref = re.search(rf"\b{PHOTO}\b", t)
    plate = re.search(PLATE, t)
    if not ref and not plate:
        return None
    selection = {}
    if not ref and plate:
        selection["referenced"] = True
    if ref:
        ident = re.search(rf"\b{PHOTO} (?:number |id |#)?(\d+)\b", t)
        named = re.search(rf"\b{PHOTO} (?:called|named) ([\w -]{{1,48}})$", t)
        if ident:
            if len(ident[1]) > 15:
                return make("unknown")
            selection["photo_id"] = int(ident[1])
        elif named:
            selection["label"] = named[1].strip()
        elif re.search(r"\b(?:previous|prior|second last|before last)\b", t):
            selection["previous"] = True
        elif re.search(r"\b(?:first|second|third|yesterday|today|oldest|morning|earlier|ago|called|named)\b", t):
            return make("photo_reference_error")
        elif re.search(rf"\b{PHOTO} (?:one|two|three|four|five|six|seven|eight|nine|ten)\b", t):
            num = re.search(rf"\b{PHOTO} (\w+)", t)[1]
            selection["photo_id"] = "zero one two three four five six seven eight nine ten".split().index(num)
        elif re.search(rf"\b{PHOTO} (?:id|number)\b", t):
            return make("photo_reference_error")
        elif re.search(r"\b(?:that|this) (?:image|photo|picture)\b", t):
            selection["referenced"] = True
    if re.match(r"^(?:delete|forget|remove|clear|erase)\b", t):
        if ref and re.fullmatch(rf"(?:delete|forget|remove|erase) (?:(?:my|the|last|latest|previous|that|this|saved) )*"
                                rf"{PHOTO}(?: (?:id |number |#)?\d+| (?:named|called) [\w -]{{1,48}})?", t):
            return make("delete_photo", **selection)
        return make("photo_reference_error")
    if re.search(r"\b(?:delete|remove|clear|forget|erase|replace)\b", t):
        return make("photo_reference_error")
    if plate:
        kind = "plate"
    elif re.search(r"\b(?:read|text|written|words|says?|printed|writing|transcribe)\b", t):
        kind = "text"
    elif re.search(r"\b(?:when|what time|what date)\b", t):
        kind = "time"
    elif re.search(r"\b(?:list|which|what) (?:the )?(?:objects|items|things)\b", t):
        kind = "objects"
    else:
        kind = "visual"
    return make("ask_photo", kind=kind, question=t, **selection)
