import time

import numpy as np

from hnsw import HNSW, brute_force_knn

rng = np.random.default_rng(7)
n, dim, k = 2000, 24, 10
X = rng.normal(size=(n, dim)).astype(float)
queries = rng.normal(size=(60, dim))

idx = HNSW(dim, M=16, ef_construction=100, seed=0)
t0 = time.perf_counter()
idx.add_many(X)
build_s = time.perf_counter() - t0
print(f"indexed n={n} dim={dim} in {build_s:.2f}s, layers={idx.top_level + 1}")
print(f"graph nodes={len(idx)}, level sizes={[sum(1 for g in idx.graph if len(g) > l) for l in range(idx.top_level + 1)]}")

print("\nrecall@10 vs ef")
for ef in (10, 20, 40, 80, 160):
    hits = 0
    for q in queries:
        a, _ = idx.search(q, k=k, ef=ef)
        e, _ = brute_force_knn(X, q, k=k)
        hits += len(set(a.tolist()) & set(e.tolist()))
    print(f"  ef={ef:>3}  recall@10={hits / (len(queries) * k):.3f}")

# distance evaluations per query, and wall time
before = idx.distance_calls
t0 = time.perf_counter()
for q in queries:
    idx.search(q, k=k, ef=40)
hnsw_ms = (time.perf_counter() - t0) / len(queries) * 1000
hnsw_dists = (idx.distance_calls - before) / len(queries)

t0 = time.perf_counter()
for q in queries:
    brute_force_knn(X, q, k=k)
bf_ms = (time.perf_counter() - t0) / len(queries) * 1000

print(f"\nper query (k={k}, ef=40)")
print(f"  HNSW       {hnsw_dists:8.1f} distance evals  {hnsw_ms:7.3f} ms")
print(f"  brute force {n:7d} distance evals  {bf_ms:7.3f} ms")
print(f"  distance evals saved: {1 - hnsw_dists / n:.1%}")

# clustered data behaves differently from uniform noise
centers = rng.normal(scale=8.0, size=(20, dim))
labels = rng.integers(0, 20, size=n)
C = centers[labels] + rng.normal(scale=1.0, size=(n, dim))
idx2 = HNSW(dim, M=16, ef_construction=100, seed=0)
idx2.add_many(C)
hits = 0
for q in C[:60]:
    a, _ = idx2.search(q, k=k, ef=40)
    e, _ = brute_force_knn(C, q, k=k)
    hits += len(set(a.tolist()) & set(e.tolist()))
print(f"\nclustered data (20 gaussian clusters): recall@10 at ef=40 = {hits / 600:.3f}")
