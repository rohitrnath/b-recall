"""User-requested snapshots, separate from transient frames and object embeddings."""
from collections import Counter
from datetime import datetime
import re

import cv2
import numpy as np

from b_recall.skills.text_utils import group_rows
from b_recall.vision.preprocessing import assess_quality

# Deliberately conservative subset of Indian registrations. No OCR character guessing.
PLATE = re.compile(r"(?:[A-Z]{2}(?:\d{1,2}[A-Z]{1,3}\d{3,4}|\d{6})|\d{2}BH\d{4}[A-Z]{1,2})")


def plate_candidates(lines, *, min_score=.88, min_char=.50):
    def compact(text):
        return re.sub(r"[\s.-]", "", text.upper())

    good = [line for line in lines if line.confidence >= min_score
            and min(line.char_probs or [1]) >= min_char and compact(line.text) != "IND"]
    rows = group_rows(good)
    candidates = {compact(item.text) for item in [*good, *rows]}
    for top, bottom in zip(rows, rows[1:]):
        h = max(top.height, bottom.height)
        if abs(top.cx - bottom.cx) <= 2 * h and 0 < bottom.cy - top.cy <= 2.5 * h:
            candidates.add(compact(top.text + bottom.text))
    return sorted(item for item in candidates if PLATE.fullmatch(item))


def uncertain(text, why):
    return {"response": text, "clarification": True, "clarification_reason": why}


class PhotoMemory:
    def __init__(self, tools):
        self.t = tools
        self.db = tools.repo.db
        self.s = tools.s
        self.context = None

    def focus(self, pid):
        self.context = pid, self.t.clock()

    def recent(self):
        if self.context and 0 <= self.t.clock() - self.context[1] <= self.s.get("photos.context_s"):
            return self.context[0]
        return None

    def save(self, label=""):
        limit = int(self.s.get("photos.max_saved"))
        if self.db.q1("SELECT count(*) n FROM photos")["n"] >= limit:
            return uncertain("Photo storage is full. Delete a saved photo first.", "full")
        frames = self.t._capture(3)
        ranked = [(assess_quality(f.image, **self.t.q_kw), f) for f in frames]
        best = max(((q.score, f) for q, f in ranked if q.acceptable), key=lambda p: p[0], default=None)
        if not best:
            return uncertain("The picture is too dark, bright or blurry. Please try again.", "poor_quality")
        frame = best[1]
        # Preserve the field of view and pixel dimensions even for a high-resolution phone.
        for quality in (96, 90, 82):
            ok, enc = cv2.imencode(".jpg", frame.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok and enc.nbytes <= self.s.get("photos.max_bytes"):
                break
        else:
            return uncertain("I couldn't store that image. Try a lower resolution.", "photo_size")
        self.t.last_visual = {"kind": "objects", "frames": [(frame.image, [], None)]}
        jpeg, stamp = enc.tobytes(), frame.captured_at

        def commit():
            with self.db.tx() as c:
                if c.execute("SELECT COUNT(*) FROM photos").fetchone()[0] >= limit:
                    return "Photo storage is full. No photo saved."
                pid = c.execute("INSERT INTO photos(label,captured_at,jpeg) VALUES(?,?,?)",
                                (label, stamp, jpeg)).lastrowid
            self.focus(pid)
            return f"Saved photo {pid} on this device."

        self.t.fsm.set_pending("save_photo", {}, commit, "Discarded. No photo saved.")
        name = f" as {label}" if label else ""
        return {"response": f"Save this photo{name} locally until you delete it?"}

    def list_photos(self):
        records = [dict(row) for row in self.db.q("SELECT id,label,captured_at FROM photos ORDER BY id DESC")]
        names = [f"Photo {r['id']} {r['label']} at {self.when(r)}" for r in records]
        return {"response": ". ".join(names) if names else "No saved photos.", "photos": records}

    @staticmethod
    def when(row):
        return datetime.fromtimestamp(row["captured_at"]).astimezone().strftime("%d %b %Y %H:%M %Z")

    def _lookup(self, photo_id=None, label=None, previous=False, referenced=False):
        if referenced and self.recent() is not None:
            photo_id = self.context[0]
        if photo_id is not None:
            return self.db.q1("SELECT * FROM photos WHERE id=?", (photo_id,))
        if label:
            matches = self.db.q("SELECT id FROM photos WHERE label=? ORDER BY id DESC LIMIT 2", (label,))
            if len(matches) > 1:
                return "ambiguous"
            return self._lookup(photo_id=matches[0]["id"]) if matches else None
        return self.db.q1("SELECT * FROM photos ORDER BY id DESC LIMIT 1 OFFSET ?", (int(previous),))

    def handle(self, delete=False, kind="", question="", **reference):
        row = self._lookup(**reference)
        if row is None:
            return uncertain("I can't find that photo. Ask me to list photos or capture an image.", "missing_photo")
        if row == "ambiguous":
            return uncertain("Several photos have that name. List photos and use the photo number.", "ambiguous_photo")
        pid = row["id"]
        if delete:
            def commit():
                with self.db.tx() as c:
                    c.execute("DELETE FROM photos WHERE id=?", (pid,))
                self.context = None
                return f"Deleted photo {pid}."
            self.t.fsm.set_pending("delete_photo", {"photo_id": pid}, commit, "I kept the photo.")
            return {"response": f"Delete photo {pid} taken {self.when(row)}?", "photo_id": pid}
        self.focus(pid)
        meta = {"photo_id": pid, "captured_at": row["captured_at"], "source": "saved_photo"}
        if kind == "time":
            return {**meta, "response": f"Photo {pid} was taken {self.when(row)}."}
        image = cv2.imdecode(np.frombuffer(row["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return {**meta, **uncertain("I couldn't open that saved photo.", "invalid_photo")}
        self.t.last_visual = {"kind": "objects", "frames": [(image, [], None)]}
        return {**meta, **self._answer(image, kind, question)}

    def live_view(self, kind, question):
        frame = self.t._capture(1)[0]
        self.t.last_visual = {"kind": "objects", "frames": [(frame.image, [], None)]}
        return {"source": "view", **self._answer(frame.image, kind, question, live=True)}

    def _answer(self, image, kind, question, live=False):
        source = "current view" if live else "saved photo"
        if kind in {"plate", "text"}:
            ocr = self.t.hub.get("ocr")
            lines = ocr.run(image)
            self.t.last_visual = {"kind": "ocr", "frames": [(image, lines)]}
            if kind == "plate":
                plates = plate_candidates(lines)
                plausible = set(plate_candidates(lines, min_score=.65, min_char=0))
                if not plates and len(plausible) <= 1 and max(image.shape[:2]) > self.s.get("ocr.det_limit_side"):
                    # An exact repeat at two scales may support a borderline line. Weak reads
                    # below .80 can only veto an ambiguous answer, never produce a plate.
                    first = set(plate_candidates(lines, min_score=.80))
                    lines = ocr.run(image, limit_side=self.s.get("ocr.plate_retry_side"))
                    self.t.last_visual = {"kind": "ocr", "frames": [(image, lines)]}
                    plates = plate_candidates(lines)
                    if not plates:
                        plates = sorted(first.intersection(plate_candidates(lines, min_score=.80)))
                    plausible.update(plate_candidates(lines, min_score=.65, min_char=0))
                if len(plausible.union(plates)) > 1:
                    return uncertain("I see multiple plate numbers. Save a closer view of one.", "multiple_plates")
                if not plates:
                    return uncertain("I couldn't read a reliable plate number. Try a closer view.", "unclear_plate")
                return {"response": "The plate appears to read " + " ".join(plates[0]) + ".", "plate": plates[0]}
            text = " / ".join(r.text for r in group_rows([l for l in lines if l.confidence >= 0.75]))
            if not text:
                return uncertain(f"I couldn't read text in the {source}.", "no_text")
            return {"response": "I can read " + text[:320], "text": text}

        pipeline = self.s.get("photos.pipeline")
        use_vision = self.s.get("photos.use_vlm")
        # Both profiles share the same storage and safety checks. Only scene perception changes.
        if kind == "objects" and pipeline == "generic":
            return self._vision(image, question, source)
        if kind == "visual" and use_vision:
            return self._vision(image, question, source)

        if kind == "visual" and not re.search(r"\b(?:what (?:is|was|do you see) (?:shown )?in|describe|identify)\b",
                                              question.lower()):
            return uncertain("That question needs the local vision model. I can list objects or read text.",
                             "vision_disabled")
        dets = self.t.hub.get("detector").detect(image)
        self.t.last_visual = {"kind": "objects", "frames": [(image, dets, None)]}
        counts = Counter(d.label for d in dets)
        if not counts:
            if pipeline == "lightweight" and use_vision:
                return self._vision(image, question, source)
            return uncertain(f"I couldn't identify objects in the {source}.", "no_objects")
        detail = ", ".join(f"{name} ({n})" for name, n in counts.most_common(8))
        return {"response": f"Detected objects in the {source}: " + detail + ".", "objects": dict(counts)}

    def _vision(self, image, question, source):
        from b_recall.vlm.photo_qa import answer_photo
        self.t.hub.invoked.add("qwen35-vision")
        with self.t.prof.stage("photo_qa"):
            answer = answer_photo(image, question, self.s.get("router.port"), self.s.get("photos.timeout_s"))
        if not answer or answer.lower().rstrip(".") == "unclear":
            return uncertain("I couldn't verify an answer. Check the local vision server or try another photo.",
                             "vision_unavailable_or_unclear")
        return {"response": f"From the {source}, {answer}", "visual_answer": answer}
