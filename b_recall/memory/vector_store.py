"""NumPy cosine-similarity vector store (exact search, L2-normalised float32 matrix)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Match:
    owner_id: int
    score: float          # best cosine similarity over that owner's reference embeddings
    second_score: float   # best score of the next DISTINCT owner
    margin: float


class VectorStore:
    """Holds vectors of ONE encoder id/version. Each row is tagged with its owner id."""

    def __init__(self, encoder_id: str, dim: int):
        self.encoder_id, self.dim = encoder_id, dim
        self.mat = np.zeros((0, dim), np.float32)
        self.owners = np.zeros((0,), np.int64)

    def __len__(self):
        return int(self.mat.shape[0])

    def load(self, rows: list[tuple[int, int, np.ndarray]]):
        if rows:
            self.mat = np.stack([r[2] for r in rows]).astype(np.float32)
            self.owners = np.array([r[1] for r in rows], np.int64)
        else:
            self.mat = np.zeros((0, self.dim), np.float32)
            self.owners = np.zeros((0,), np.int64)
        assert self.mat.shape[1] == self.dim

    def add(self, owner_id: int, vec: np.ndarray):
        assert vec.shape[-1] == self.dim, "encoder dimension mismatch"
        self.mat = np.vstack([self.mat, vec[None].astype(np.float32)])
        self.owners = np.append(self.owners, owner_id)

    def remove_owner(self, owner_id: int):
        m = self.owners != owner_id
        self.mat, self.owners = self.mat[m], self.owners[m]

    def owner_scores(self, q: np.ndarray) -> dict[int, float]:
        """Best cosine per owner (max over that owner's reference embeddings), vectorised."""
        if len(self) == 0:
            return {}
        s = self.mat @ q.astype(np.float32)
        uniq, inv = np.unique(self.owners, return_inverse=True)
        best = np.full(len(uniq), -np.inf, np.float32)
        np.maximum.at(best, inv, s)
        return {int(o): float(v) for o, v in zip(uniq, best)}

    def search(self, q: np.ndarray, k: int = 5) -> list[Match]:
        sc = self.owner_scores(q)
        ranked = sorted(sc.items(), key=lambda kv: -kv[1])[:max(k, 2)]
        res = []
        for i, (o, s) in enumerate(ranked[:k]):
            second = ranked[1][1] if (i == 0 and len(ranked) > 1) else (ranked[0][1] if i > 0 else -1.0)
            res.append(Match(o, s, second, s - second))
        return res
