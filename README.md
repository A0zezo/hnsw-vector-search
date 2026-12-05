# hnsw-vector-search

HNSW (hierarchical navigable small world) approximate nearest-neighbour index written in plain Python and NumPy. Squared Euclidean distance, no faiss, no hnswlib.

## What is here

- `hnsw/index.py` - the index: layered graph, level sampling, greedy descent, `search_layer` with a candidate heap, neighbour pruning to `M`, and a `brute_force_knn` reference implementation.
- `tests/test_index.py` - self-query, recall against brute force, neighbour caps, layer distribution, empty index.
- `demo.py` - recall/ef curve, distance evaluations per query, wall-clock comparison, clustered data.

## Run it

```
pip install numpy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
indexed n=2000 dim=24 in 1.82s, layers=3
graph nodes=2000, level sizes=[2000, 124, 7]

recall@10 vs ef
  ef= 10  recall@10=0.728
  ef= 20  recall@10=0.833
  ef= 40  recall@10=0.890
  ef= 80  recall@10=0.945
  ef=160  recall@10=0.970

per query (k=10, ef=40)
  HNSW          412.4 distance evals    0.401 ms
  brute force    2000 distance evals    0.105 ms
  distance evals saved: 79.4%

clustered data (20 gaussian clusters): recall@10 at ef=40 = 0.753
```

Tests: `5 passed in 0.71s`

## What the numbers say

- Recall climbs with `ef` and reaches 0.970 at `ef=160` for `k=10` on 2000 uniform-random vectors in 24 dimensions. It is an approximation, not exact search.
- HNSW evaluates ~412 distances per query instead of 2000, a 79% reduction. In wall-clock time it is still *slower* here (0.40 ms vs 0.11 ms) because the brute-force scan is one vectorised NumPy call while the graph walk is Python loops. The algorithmic saving only turns into a time saving once the data set is large enough that the full scan stops fitting in cache, which is well beyond 2000 vectors.
- Clustered data is harder for this build: recall@10 at `ef=40` falls from 0.890 on uniform noise to 0.753 on 20 Gaussian clusters. Neighbour selection here keeps the M closest candidates; the heuristic from the original paper (diversify neighbours across directions) is what normally closes that gap and is not implemented.
- Level sizes came out `[2000, 124, 7]` for `M=16`, i.e. roughly one node in 16 reaches the next layer, as expected from `mL = 1/ln(M)`.

## Limits

- Pure Python, single thread, no deletions, no persistence, no metric other than squared Euclidean.
- Built for reading and for small experiments; use `hnswlib` or `faiss` for production.
