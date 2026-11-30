"""MQAR data: course generator (query-position classification).  Label = value-128 (64 classes) at query positions."""
from __future__ import annotations
import gzip, json, sys
import numpy as np
from .config import CACHE, DATA_REPO

KS = (4, 8, 16); REGIMES = ("near", "far", "mixed")
COMBOS = [(k, r) for k in KS for r in REGIMES]


def _gen():
    sys.path.insert(0, str(DATA_REPO / "scripts"))
    import mqar_generator as g
    return g


def _pack(exs, T=256):
    n = len(exs)
    tok = np.zeros((n, T), np.uint8); lab = np.full((n, T), -100, np.int16); dist = np.zeros((n, T), np.int16)
    K = np.zeros(n, np.int16); reg = np.zeros(n, np.int8)
    for i, e in enumerate(exs):
        tok[i] = e["tokens"]
        for p, a, d in zip(e["query_positions"], e["answer_ids"], e["distances"]):
            lab[i, p] = a - 128; dist[i, p] = d
        K[i] = e["K"]; reg[i] = REGIMES.index(e["regime"])
    return dict(tokens=tok, labels=lab, dist=dist, K=K, regime=reg)


def load_eval(split: str, n_per: int):
    """Frozen course files (development/test).  Returns packed arrays restricted to first n_per per (K,regime)."""
    f = DATA_REPO / "data" / "mqar" / f"mqar_{'test' if split == 'test' else 'development'}.jsonl.gz"
    cnt, exs = {}, []
    with gzip.open(f, "rt") as fh:
        for line in fh:
            e = json.loads(line); key = (e["K"], e["regime"])
            if cnt.get(key, 0) < n_per:
                cnt[key] = cnt.get(key, 0) + 1; exs.append(e)
    return _pack(exs)


def build_train(n: int):
    """n training examples cycling over the 9 (K,regime) cells, from the 'train' split of the generator (cached)."""
    path = CACHE / f"mqar_train_{n}.npz"
    if path.exists():
        z = np.load(path); return {k: z[k] for k in z.files}
    g = _gen(); exs = []
    for i in range(n):
        k, r = COMBOS[i % 9]
        exs.append(g.make_example("train", k, r, i // 9))
    d = _pack(exs); CACHE.mkdir(parents=True, exist_ok=True); np.savez(path, **d)
    return d
