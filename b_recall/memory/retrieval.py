"""Domain repository over the SQLite database + in-memory NumPy vector indices."""
from __future__ import annotations

import json
from decimal import Decimal

import numpy as np

from b_recall.memory.database import Database
from b_recall.memory.vector_store import VectorStore


class MemoryRepository:
    def __init__(self, db: Database, encoder_id: str, encoder_version: str, dim: int):
        self.db = db
        self.encoder_id, self.encoder_version, self.dim = encoder_id, encoder_version, dim
        self.objects_index = VectorStore(encoder_id, dim)
        self.products_index = VectorStore(encoder_id, dim)
        self.reload_indices()

    def reload_indices(self):
        self.objects_index.load(self.db.embeddings_for("object", self.encoder_id, self.encoder_version))
        self.products_index.load(self.db.embeddings_for("product", self.encoder_id, self.encoder_version))

    # ------------------------------------------------------------------ parking
    def save_parking(self, reading: dict, captured_at: float, confirmed_at: float, scene_vec=None) -> int:
        with self.db.tx() as c:
            c.execute("UPDATE parking_sessions SET active=0 WHERE active=1")       # replace existing
            emb_id = None
            if scene_vec is not None:
                emb_id = self.db.add_embedding(c, "scene", 0, scene_vec, self.encoder_id, self.encoder_version,
                                               None, captured_at)
            cur = c.execute(
                "INSERT INTO parking_sessions(floor_raw,floor,zone,bay_raw,bay,landmark,raw_ocr,confidence,captured_at,"
                "confirmed_at,active,scene_embedding_id) VALUES(?,?,?,?,?,?,?,?,?,?,1,?)",
                (reading.get("floor"), reading.get("floor"), reading.get("zone"), reading.get("bay_raw"),
                 reading.get("bay"), reading.get("landmark"), json.dumps(reading.get("raw_texts", [])),
                 reading.get("confidence"), captured_at, confirmed_at, emb_id))
            return cur.lastrowid

    def active_parking(self) -> dict | None:
        r = self.db.q1("SELECT * FROM parking_sessions WHERE active=1 ORDER BY captured_at DESC LIMIT 1")
        return dict(r) if r else None

    def parking_history(self) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM parking_sessions ORDER BY captured_at DESC")]

    def clear_parking(self, when: float) -> int:
        with self.db.tx() as c:
            return c.execute("UPDATE parking_sessions SET active=0, cleared_at=? WHERE active=1", (when,)).rowcount

    # ------------------------------------------------------------------ objects
    def find_object(self, name: str) -> dict | None:
        n = name.lower().strip()
        r = self.db.q1("SELECT * FROM objects WHERE deleted_at IS NULL AND name=?", (n,))
        if r:
            return dict(r)
        rows = self.object_candidates(n)
        return rows[0] if len(rows) == 1 else None

    def object_candidates(self, name: str) -> list[dict]:
        """Treat '%' and '_' literally and never select the first of multiple aliases."""
        n = name.lower().strip()
        return [dict(r) for r in self.db.q(
            "SELECT DISTINCT o.* FROM objects o LEFT JOIN object_aliases a ON a.object_id=o.id "
            "WHERE o.deleted_at IS NULL AND (a.alias=? OR instr(' ' || o.name || ' ', ' ' || ? || ' ')>0) "
            "ORDER BY o.name", (n, n))]

    def object_by_id(self, oid: int) -> dict | None:
        r = self.db.q1("SELECT * FROM objects WHERE id=?", (oid,))
        return dict(r) if r else None

    def register_object(self, name: str, category: str, vecs: list, qualities: list, location: str | None,
                        captured_at: float, confirmed_at: float, confidence: float, replace: bool = False) -> int:
        n = name.lower().strip()
        with self.db.tx() as c:
            ex = c.execute("SELECT id FROM objects WHERE deleted_at IS NULL AND name=?", (n,)).fetchone()
            if ex and not replace:
                oid = ex["id"]
            else:
                if ex:
                    c.execute("UPDATE objects SET deleted_at=? WHERE id=?", (confirmed_at, ex["id"]))
                oid = c.execute("INSERT INTO objects(name,category,created_at) VALUES(?,?,?)",
                                (n, category, confirmed_at)).lastrowid
                last = n.split()[-1]
                if last != n:
                    c.execute("INSERT OR IGNORE INTO object_aliases VALUES(?,?)", (oid, last))
            for v, q in zip(vecs, qualities):
                self.db.add_embedding(c, "object", oid, v, self.encoder_id, self.encoder_version, q, captured_at)
            c.execute("INSERT INTO observations(object_id,location,captured_at,confidence,confirmed,confirmed_at,source)"
                      " VALUES(?,?,?,?,1,?,?)", (oid, location, captured_at, confidence, confirmed_at, "register"))
        self.reload_indices()
        return oid

    def add_observation(self, oid: int, location: str | None, captured_at: float, confidence: float,
                        confirmed: bool, confirmed_at: float | None, source: str) -> int:
        with self.db.tx() as c:
            return c.execute("INSERT INTO observations(object_id,location,captured_at,confidence,confirmed,confirmed_at,source)"
                             " VALUES(?,?,?,?,?,?,?)",
                             (oid, location, captured_at, confidence, int(confirmed), confirmed_at, source)).lastrowid

    def latest_confirmed(self, oid: int) -> dict | None:
        r = self.db.q1("SELECT * FROM observations WHERE object_id=? AND confirmed=1 ORDER BY captured_at DESC, id DESC LIMIT 1",
                       (oid,))
        return dict(r) if r else None

    def last_seen(self, oid: int) -> dict | None:
        r = self.db.q1("SELECT * FROM observations WHERE object_id=? ORDER BY captured_at DESC, id DESC LIMIT 1", (oid,))
        return dict(r) if r else None

    def observation_history(self, oid: int) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM observations WHERE object_id=? ORDER BY captured_at", (oid,))]

    def list_objects(self) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM objects WHERE deleted_at IS NULL ORDER BY name")]

    def forget_object(self, oid: int, when: float) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE objects SET deleted_at=? WHERE id=?", (when, oid))
            c.execute("DELETE FROM embeddings WHERE owner_type='object' AND owner_id=?", (oid,))
            c.execute("DELETE FROM observations WHERE object_id=?", (oid,))
        self.objects_index.remove_owner(oid)

    def ref_count(self, oid: int) -> int:
        return self.db.q1("SELECT COUNT(*) n FROM embeddings WHERE owner_type='object' AND owner_id=?", (oid,))["n"]

    # ------------------------------------------------------------------ products
    def list_products(self) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM products WHERE deleted_at IS NULL")]

    def save_product_price(self, reading: dict, vec, captured_at: float, confirmed_at: float,
                           product_id: int | None = None) -> int:
        with self.db.tx() as c:
            if product_id is None:
                product_id = c.execute(
                    "INSERT INTO products(name,name_norm,quantity_value,quantity_unit,created_at) VALUES(?,?,?,?,?)",
                    (reading["name"], reading["name_norm"], reading.get("quantity_value"), reading.get("quantity_unit"),
                     confirmed_at)).lastrowid
                if vec is not None:
                    self.db.add_embedding(c, "product", product_id, vec, self.encoder_id, self.encoder_version, None,
                                          captured_at)
            # duplicate suppression: identical price already recorded within 60 s
            dup = c.execute("SELECT id FROM price_history WHERE product_id=? AND price=? AND ABS(captured_at-?)<60",
                            (product_id, reading["price"], captured_at)).fetchone()
            if not dup:
                c.execute("INSERT INTO price_history(product_id,price,currency,mrp,raw_ocr,confidence,captured_at,confirmed_at)"
                          " VALUES(?,?,?,?,?,?,?,?)",
                          (product_id, reading["price"], reading.get("currency"), reading.get("mrp"),
                           reading.get("raw_text"), reading.get("confidence"), captured_at, confirmed_at))
        self.reload_indices()
        return product_id

    def latest_price(self, pid: int) -> dict | None:
        r = self.db.q1("SELECT * FROM price_history WHERE product_id=? ORDER BY captured_at DESC, id DESC LIMIT 1", (pid,))
        return dict(r) if r else None

    def price_history(self, pid: int) -> list[dict]:
        return [dict(r) for r in self.db.q("SELECT * FROM price_history WHERE product_id=? ORDER BY captured_at", (pid,))]

    def forget_product(self, pid: int, when: float):
        with self.db.tx() as c:
            c.execute("UPDATE products SET deleted_at=? WHERE id=?", (when, pid))
        self.products_index.remove_owner(pid)
