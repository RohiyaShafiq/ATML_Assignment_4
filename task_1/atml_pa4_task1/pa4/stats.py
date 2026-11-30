"""Paired bootstrap confidence intervals (numpy only).

* HellaSwag: resample examples (same indices for both conditions) -> CI on accuracy / acc_norm difference.
* Perplexity: resample whole fixed evaluation WINDOWS (same indices for both conditions), recompute pooled token NLL
  = sum(window NLL)/sum(window token count), then exponentiate.
"""
from __future__ import annotations

import numpy as np

SEED = 6304


def _ci(x, alpha=0.05):
    return [float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))]


def boot_idx(n, B, seed=SEED):
    rng = np.random.RandomState(seed)
    return rng.randint(0, n, size=(B, n))


def paired_ppl(nll_a, cnt_a, nll_b, cnt_b, B=10000, seed=SEED):
    """Difference b - a in pooled NLL and PPL, with 95% percentile CI. Windows must be the same set."""
    assert (cnt_a == cnt_b).all() and len(nll_a) == len(nll_b)
    n = len(nll_a)
    idx = boot_idx(n, B, seed)
    cnt = cnt_a.astype(np.float64)
    pa = nll_a[idx].sum(1) / cnt[idx].sum(1)
    pb = nll_b[idx].sum(1) / cnt[idx].sum(1)
    obs_a, obs_b = nll_a.sum() / cnt.sum(), nll_b.sum() / cnt.sum()
    d_nll = pb - pa
    d_ppl = np.exp(pb) - np.exp(pa)
    return {"nll_a": float(obs_a), "nll_b": float(obs_b), "ppl_a": float(np.exp(obs_a)), "ppl_b": float(np.exp(obs_b)),
            "delta_nll": float(obs_b - obs_a), "delta_nll_ci95": _ci(d_nll),
            "delta_ppl": float(np.exp(obs_b) - np.exp(obs_a)), "delta_ppl_ci95": _ci(d_ppl),
            "excludes_zero": bool(_ci(d_ppl)[0] > 0 or _ci(d_ppl)[1] < 0), "n_windows": n, "B": B}


def paired_ppl_vs_ref_ci(nll, cnt, B=10000, seed=SEED):
    """CI of a single condition's PPL (window bootstrap)."""
    idx = boot_idx(len(nll), B, seed)
    p = np.exp(nll[idx].sum(1) / cnt[idx].sum(1))
    return _ci(p)


def paired_hs(ll_a, ll_b, gold, char_len, B=10000, seed=SEED):
    n = min(len(ll_a), len(ll_b))
    ll_a, ll_b, gold, cl = ll_a[:n], ll_b[:n], gold[:n], char_len[:n]
    out = {"n": n, "B": B}
    idx = boot_idx(n, B, seed)
    for key, fa, fb in [("acc", ll_a, ll_b), ("acc_norm", ll_a / cl, ll_b / cl)]:
        ca = (fa.argmax(1) == gold).astype(np.float64)
        cb = (fb.argmax(1) == gold).astype(np.float64)
        d = cb[idx].mean(1) - ca[idx].mean(1)
        out[key] = {"a": float(ca.mean()), "b": float(cb.mean()), "delta": float(cb.mean() - ca.mean()),
                    "ci95": _ci(d), "excludes_zero": bool(_ci(d)[0] > 0 or _ci(d)[1] < 0)}
    return out
