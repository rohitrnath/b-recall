"""SQLite persistent memory (unified schema). No external services.

Embeddings are stored as raw little-endian bytes with explicit dim + dtype + encoder id/version;
vectors from different encoders are never mixed (queries filter on encoder id+version)."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS encoders (
  id TEXT PRIMARY KEY, version TEXT NOT NULL, dim INTEGER NOT NULL, dtype TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS objects (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, category TEXT,
  created_at REAL NOT NULL, deleted_at REAL);
CREATE UNIQUE INDEX IF NOT EXISTS ux_objects_name_live ON objects(name) WHERE deleted_at IS NULL;
CREATE TABLE IF NOT EXISTS object_aliases (
  object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE, alias TEXT NOT NULL,
  PRIMARY KEY (object_id, alias));
CREATE TABLE IF NOT EXISTS embeddings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, owner_type TEXT NOT NULL CHECK(owner_type IN ('object','product','scene')),
  owner_id INTEGER NOT NULL, encoder_id TEXT NOT NULL REFERENCES encoders(id), encoder_version TEXT NOT NULL,
  dim INTEGER NOT NULL, dtype TEXT NOT NULL, vector BLOB NOT NULL, quality REAL, captured_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS ix_emb_owner ON embeddings(owner_type, owner_id);
CREATE TABLE IF NOT EXISTS observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, object_id INTEGER NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
  location TEXT, captured_at REAL NOT NULL, confidence REAL, confirmed INTEGER NOT NULL DEFAULT 0,
  confirmed_at REAL, source TEXT);
CREATE INDEX IF NOT EXISTS ix_obs_obj ON observations(object_id, captured_at);
CREATE TABLE IF NOT EXISTS parking_sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, floor_raw TEXT, floor TEXT, zone TEXT, bay_raw TEXT, bay INTEGER,
  landmark TEXT, raw_ocr TEXT, confidence REAL, captured_at REAL NOT NULL, confirmed_at REAL,
  active INTEGER NOT NULL DEFAULT 1, scene_embedding_id INTEGER, cleared_at REAL);
CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, name_norm TEXT NOT NULL,
  quantity_value TEXT, quantity_unit TEXT, created_at REAL NOT NULL, deleted_at REAL);
CREATE TABLE IF NOT EXISTS price_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, product_id INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
  price TEXT NOT NULL, currency TEXT, mrp TEXT, raw_ocr TEXT, confidence REAL,
  captured_at REAL NOT NULL, confirmed_at REAL);
CREATE INDEX IF NOT EXISTS ix_price_prod ON price_history(product_id, captured_at);
CREATE TABLE IF NOT EXISTS photos (
  id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, captured_at REAL NOT NULL, jpeg BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS confirmations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT NOT NULL, payload TEXT, outcome TEXT NOT NULL,
  created_at REAL NOT NULL, resolved_at REAL);
"""


def vec_to_blob(v: np.ndarray) -> tuple[bytes, int, str]:
    a = np.ascontiguousarray(v, dtype="<f4")
    return a.tobytes(), int(a.size), "float32-le"


def blob_to_vec(b: bytes, dim: int, dtype: str) -> np.ndarray:
    assert dtype == "float32-le", dtype
    a = np.frombuffer(b, dtype="<f4")
    assert a.size == dim, (a.size, dim)
    return a.astype(np.float32)


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self.conn.execute("INSERT OR IGNORE INTO meta(key,value) VALUES('schema_version','1')")
        self.reads = 0
        self.writes = 0

    @contextmanager
    def tx(self):
        """Transactional write: all-or-nothing."""
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
            self.conn.execute("COMMIT")
            self.writes += 1
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def q(self, sql, args=()):
        self.reads += 1
        return self.conn.execute(sql, args).fetchall()

    def q1(self, sql, args=()):
        self.reads += 1
        return self.conn.execute(sql, args).fetchone()

    def close(self):
        self.conn.close()

    # ---------- encoders / embeddings ----------
    def ensure_encoder(self, c, encoder_id: str, version: str, dim: int, dtype: str = "float32-le"):
        row = c.execute("SELECT version, dim FROM encoders WHERE id=?", (encoder_id,)).fetchone()
        if row is None:
            c.execute("INSERT INTO encoders VALUES(?,?,?,?,?)", (encoder_id, version, dim, dtype, time.time()))
        elif row["dim"] != dim:
            raise ValueError(f"encoder {encoder_id} dim mismatch {row['dim']} != {dim}")

    def add_embedding(self, c, owner_type, owner_id, vec, encoder_id, encoder_version, quality, captured_at):
        blob, dim, dtype = vec_to_blob(vec)
        self.ensure_encoder(c, encoder_id, encoder_version, dim, dtype)
        cur = c.execute("INSERT INTO embeddings(owner_type,owner_id,encoder_id,encoder_version,dim,dtype,vector,quality,captured_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?)",
                        (owner_type, owner_id, encoder_id, encoder_version, dim, dtype, blob, quality, captured_at))
        return cur.lastrowid

    def embeddings_for(self, owner_type, encoder_id, encoder_version, owner_id=None):
        sql = ("SELECT e.id, e.owner_id, e.vector, e.dim, e.dtype FROM embeddings e "
               "WHERE e.owner_type=? AND e.encoder_id=? AND e.encoder_version=?")
        args = [owner_type, encoder_id, encoder_version]
        if owner_id is not None:
            sql += " AND e.owner_id=?"
            args.append(owner_id)
        if owner_type == "object":
            sql += " AND e.owner_id IN (SELECT id FROM objects WHERE deleted_at IS NULL)"
        if owner_type == "product":
            sql += " AND e.owner_id IN (SELECT id FROM products WHERE deleted_at IS NULL)"
        rows = self.q(sql, args)
        return [(r["id"], r["owner_id"], blob_to_vec(r["vector"], r["dim"], r["dtype"])) for r in rows]

    def log_confirmation(self, action: str, payload: dict, outcome: str, created_at: float):
        with self.tx() as c:
            c.execute("INSERT INTO confirmations(action,payload,outcome,created_at,resolved_at) VALUES(?,?,?,?,?)",
                      (action, json.dumps(payload, default=str), outcome, created_at, time.time()))

    def counts(self) -> dict:
        out = {}
        for t in ["objects", "embeddings", "observations", "parking_sessions", "products", "price_history", "confirmations"]:
            out[t] = self.q1(f"SELECT COUNT(*) n FROM {t}")["n"]
        out["live_objects"] = self.q1("SELECT COUNT(*) n FROM objects WHERE deleted_at IS NULL")["n"]
        out["active_parking"] = self.q1("SELECT COUNT(*) n FROM parking_sessions WHERE active=1")["n"]
        return out
