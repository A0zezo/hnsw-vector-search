"""A small HNSW (hierarchical navigable small world) index in pure Python + NumPy.

Distance is squared Euclidean. The graph is built with the usual
insert / search_layer / greedy-descent procedure. Intended for study and for
small data sets, not as a replacement for faiss or hnswlib.
"""
from __future__ import annotations

import heapq

import numpy as np


def brute_force_knn(vectors: np.ndarray, query: np.ndarray, k: int = 10):
    """Exact k nearest neighbours by full scan. Returns (ids, distances)."""
    d = ((vectors - query) ** 2).sum(axis=1)
    order = np.argsort(d)[:k]
    return order, d[order]


class HNSW:
    def __init__(self, dim: int, M: int = 16, ef_construction: int = 100, seed: int = 0):
        self.dim = dim
        self.M = M
        self.ef_construction = ef_construction
        self.mL = 1.0 / np.log(M)
        self.rng = np.random.default_rng(seed)
        self.vectors = np.zeros((0, dim))
        self.graph = []          # node -> list (one set per level) of neighbour ids
        self.entry_point = None
        self.top_level = -1
        self.distance_calls = 0  # instrumentation for the demo

    # ---------- internals ----------
    def _dists(self, q: np.ndarray, ids) -> np.ndarray:
        ids = list(ids)
        if not ids:
            return np.zeros(0)
        self.distance_calls += len(ids)
        return ((self.vectors[ids] - q) ** 2).sum(axis=1)

    def _greedy(self, q: np.ndarray, cur: int, layer: int) -> int:
        """Walk to the local minimum of the distance on one layer."""
        cur_d = float(self._dists(q, [cur])[0])
        improved = True
        while improved:
            improved = False
            nbrs = list(self.graph[cur][layer])
            if not nbrs:
                break
            ds = self._dists(q, nbrs)
            j = int(np.argmin(ds))
            if float(ds[j]) < cur_d:
                cur, cur_d = nbrs[j], float(ds[j])
                improved = True
        return cur

    def _search_layer(self, q: np.ndarray, entry_points, ef: int, layer: int):
        """Best-first search on one layer. Returns [(dist, id)] ascending."""
        visited = set(entry_points)
        d0 = self._dists(q, entry_points)
        cand = [(float(d), int(n)) for d, n in zip(d0, entry_points)]
        heapq.heapify(cand)
        best = [(-float(d), int(n)) for d, n in zip(d0, entry_points)]
        heapq.heapify(best)
        while cand:
            d, c = heapq.heappop(cand)
            if len(best) >= ef and d > -best[0][0]:
                break
            nbrs = [n for n in self.graph[c][layer] if n not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            for dd, n in zip(self._dists(q, nbrs), nbrs):
                dd = float(dd)
                if len(best) < ef or dd < -best[0][0]:
                    heapq.heappush(cand, (dd, int(n)))
                    heapq.heappush(best, (-dd, int(n)))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-d, n) for d, n in best)

    def _prune(self, node: int, layer: int) -> None:
        """Keep only the M closest neighbours of `node` on this layer."""
        nbrs = list(self.graph[node][layer])
        if len(nbrs) <= self.M:
            return
        ds = self._dists(self.vectors[node], nbrs)
        keep = [nbrs[j] for j in np.argsort(ds)[: self.M]]
        self.graph[node][layer] = set(keep)

    # ---------- public API ----------
    def add(self, vector: np.ndarray) -> int:
        v = np.asarray(vector, dtype=float).reshape(1, -1)
        node = len(self.vectors)
        self.vectors = np.vstack([self.vectors, v]) if node else v
        level = int(-np.log(1.0 - self.rng.random()) * self.mL)
        self.graph.append([set() for _ in range(level + 1)])

        if self.entry_point is None:
            self.entry_point, self.top_level = node, level
            return node

        cur = self.entry_point
        for lc in range(self.top_level, level, -1):
            cur = self._greedy(v[0], cur, lc)
        for lc in range(min(level, self.top_level), -1, -1):
            found = self._search_layer(v[0], [cur], self.ef_construction, lc)
            chosen = [n for _, n in found[: self.M]]
            self.graph[node][lc] = set(chosen)
            for n in chosen:
                self.graph[n][lc].add(node)
                self._prune(n, lc)
            if found:
                cur = found[0][1]
        if level > self.top_level:
            self.entry_point, self.top_level = node, level
        return node

    def add_many(self, vectors: np.ndarray) -> None:
        for v in np.asarray(vectors, dtype=float):
            self.add(v)

    def search(self, query: np.ndarray, k: int = 10, ef: int = 50):
        """Return (ids, distances) of up to k approximate nearest neighbours."""
        if self.entry_point is None:
            return np.zeros(0, dtype=int), np.zeros(0)
        q = np.asarray(query, dtype=float).ravel()
        ef = max(ef, k)
        cur = self.entry_point
        for lc in range(self.top_level, 0, -1):
            cur = self._greedy(q, cur, lc)
        found = self._search_layer(q, [cur], ef, 0)
        found = found[:k]
        return np.array([n for _, n in found], dtype=int), np.array([d for d, _ in found])

    def __len__(self) -> int:
        return len(self.vectors)
