import numpy as np

from hnsw import HNSW, brute_force_knn


def make_data(n=600, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim))


def test_self_query_returns_self_first():
    X = make_data(200)
    idx = HNSW(X.shape[1], M=8, ef_construction=50)
    idx.add_many(X)
    ids, dists = idx.search(X[42], k=5, ef=50)
    assert ids[0] == 42
    assert dists[0] == 0.0


def test_recall_against_brute_force():
    X = make_data(600)
    idx = HNSW(X.shape[1], M=16, ef_construction=100)
    idx.add_many(X)
    hits = total = 0
    for q in X[:50]:
        approx, _ = idx.search(q, k=10, ef=60)
        exact, _ = brute_force_knn(X, q, k=10)
        hits += len(set(approx.tolist()) & set(exact.tolist()))
        total += 10
    assert hits / total >= 0.95


def test_neighbour_sets_respect_M():
    X = make_data(300, dim=8)
    idx = HNSW(8, M=6, ef_construction=40)
    idx.add_many(X)
    for node, layers in enumerate(idx.graph):
        assert len(layers[0]) <= 6
        assert node not in layers[0]


def test_levels_are_geometric():
    X = make_data(400, dim=4)
    idx = HNSW(4, M=4, ef_construction=20, seed=1)
    idx.add_many(X)
    counts = np.bincount([len(g) - 1 for g in idx.graph])
    # most nodes live on layer 0 only, and higher layers get sparser
    assert counts[0] > len(X) * 0.4
    assert len(counts) >= 2


def test_empty_index():
    idx = HNSW(4)
    ids, dists = idx.search(np.zeros(4), k=3)
    assert len(ids) == 0 and len(dists) == 0
    assert len(idx) == 0
