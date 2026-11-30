"""Step 1a: exact-distribution validation of the speculative sampler on tiny Markov models.

The *same* `speculative_generate` used on the Qwen models is run with `MarkovStepper` (a model whose KV
"cache" is a token list, so rollback bugs would change later distributions).  For every test we compute
the exact joint distribution of the emitted sequences by enumeration and compare empirical sequence
frequencies with a Pearson chi-square goodness-of-fit test.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .config import Settings
from .spec import GenResult, speculative_generate, target_only_generate
from .utils import save_json


# ============================================================================== toy models
class MarkovStepper:
    """Order-k Markov 'language model' with the stepper interface; cache = list of consumed tokens."""

    def __init__(self, rows: dict, order: int):
        self.rows = rows            # tuple(last `order` tokens, left-padded with 0) -> log-prob tensor [V]
        self.order = order
        self.toks: list[int] = []

    def reset(self):
        self.toks = []

    @property
    def length(self) -> int:
        return len(self.toks)

    def _hist(self) -> tuple:
        h = self.toks[-self.order:]
        return tuple([0] * (self.order - len(h)) + h)

    def forward(self, ids: torch.Tensor, keep_logits: bool = True):
        outs = []
        for t in ids.tolist():
            self.toks.append(int(t))
            if keep_logits:
                outs.append(self.rows[self._hist()])
        return torch.stack(outs) if keep_logits else None

    def crop(self, n: int):
        del self.toks[n:]


def make_rows(V: int, order: int, seed: int, floor: float = 0.06, eos: int | None = None,
              p_eos: float = 0.22) -> dict:
    """Random transition rows, every probability >= floor (so every joint sequence has probability
    >= floor**len and expected counts stay large).  If `eos` is given that symbol is absorbing-ish:
    it has probability p_eos everywhere."""
    rng = np.random.default_rng(seed)
    rows = {}
    for hist in itertools.product(range(V), repeat=order):
        if eos is None:
            r = rng.dirichlet(np.ones(V))
            row = floor + (1 - floor * V) * r
        else:
            others = [s for s in range(V) if s != eos]
            r = rng.dirichlet(np.ones(len(others)))
            row = np.zeros(V)
            row[others] = floor + (1 - p_eos - floor * len(others)) * r
            row[eos] = p_eos
        assert abs(row.sum() - 1) < 1e-9
        rows[hist] = torch.log(torch.tensor(row, dtype=torch.float32))
    return rows


def exact_joint(rows: dict, order: int, prompt: list[int], max_new: int, eos: tuple = ()) -> dict:
    """Exact probability of every emitted sequence (EOS included, generation stops at EOS or cap)."""
    probs = {k: torch.softmax(v.double(), -1) for k, v in rows.items()}
    out: dict = {}

    def rec(seq, p):
        if len(seq) == max_new or (seq and seq[-1] in eos):
            out[tuple(seq)] = out.get(tuple(seq), 0.0) + p
            return
        ctx = (prompt + seq)[-order:]
        ctx = tuple([0] * (order - len(ctx)) + ctx)
        pr = probs[ctx]
        for s in range(len(pr)):
            if pr[s] > 0:
                rec(seq + [s], p * float(pr[s]))

    rec([], 1.0)
    assert abs(sum(out.values()) - 1) < 1e-9
    return out


def chi_square(counts: Counter, exact: dict, n: int, pool_below: float = 10.0) -> dict:
    """Pearson goodness of fit; categories with expected count < pool_below are pooled into one bin."""
    from scipy import stats
    keys = sorted(exact)
    exp = np.array([exact[k] * n for k in keys])
    obs = np.array([counts.get(k, 0) for k in keys], dtype=float)
    unexpected = sum(c for k, c in counts.items() if k not in exact)       # impossible sequences
    small = exp < pool_below
    pooled = bool(small.any())
    if pooled:
        obs = np.append(obs[~small], obs[small].sum())
        exp = np.append(exp[~small], exp[small].sum())
        if exp[-1] < 1e-9:
            obs, exp = obs[:-1], exp[:-1]
    chi2 = float(((obs - exp) ** 2 / exp).sum())
    dof = len(exp) - 1
    p = float(stats.chi2.sf(chi2, dof))
    return {"chi2": chi2, "dof": dof, "p_value": p, "n_categories": len(keys), "pooled_small_categories": pooled,
            "min_expected_count": float(min(exact[k] * n for k in keys)),
            "all_expected_ge_10": bool(all(exact[k] * n >= 10 for k in keys)), "impossible_sequences": int(unexpected)}


def run_chain(name: str, T_rows, D_rows, order: int, prompt: list[int], max_new: int, gamma: int, n: int,
              seed: int, eos: tuple = (), residual: str = "positive", target_only: bool = False) -> dict:
    cpu = torch.device("cpu")
    tgt, drf = MarkovStepper(T_rows, order), MarkovStepper(D_rows, order)
    gen = torch.Generator().manual_seed(seed)
    counts: Counter = Counter()
    acc = exa = prop = rounds = 0
    full_rounds = 0
    max_len = 0
    for _ in range(n):
        if target_only:
            r = target_only_generate(tgt, prompt, max_new, gen, eos=eos, device=cpu)
        else:
            r = speculative_generate(tgt, drf, prompt, max_new, gamma, gen, eos=eos, residual=residual, device=cpu)
            acc += r.accepted; exa += r.examined; prop += r.proposed; rounds += r.n_rounds
            full_rounds += sum(1 for k, g in zip(r.k_hist, r.g_hist) if k == g)
            # cache invariants after generation
            assert tgt.length == len(prompt) + len(r.tokens) - 1, "target cache length inconsistent"
            assert drf.length <= tgt.length
            assert tgt.toks == (prompt + r.tokens)[:-1], "target cache content differs from emitted prefix"
            assert drf.toks == (prompt + r.tokens)[: drf.length], "draft cache content differs from emitted prefix"
        assert len(r.tokens) <= max_new
        if eos:
            assert all(t not in eos for t in r.tokens[:-1]), "token emitted after EOS"
        counts[tuple(r.tokens)] += 1
        max_len = max(max_len, len(r.tokens))
    exact = exact_joint(T_rows, order, prompt, max_new, eos)
    res = chi_square(counts, exact, n)
    res.update({"name": name, "gamma": gamma, "n": n, "seed": seed, "order": order, "max_new": max_new,
                "residual": residual, "target_only": target_only,
                "accepted_over_examined": acc / exa if exa else None, "rounds": rounds,
                "full_accept_rounds": full_rounds})
    res["_counts"] = counts
    res["_exact"] = exact
    return res


def _table(res: dict) -> list[dict]:
    n = res["n"]
    rows = []
    for k in sorted(res["_exact"]):
        e = res["_exact"][k] * n
        o = res["_counts"].get(k, 0)
        rows.append({"sequence": "".join(map(str, k)), "exact_prob": res["_exact"][k], "expected_count": e,
                     "observed_count": o, "observed_freq": o / n, "z": (o - e) / math.sqrt(e * (1 - res["_exact"][k]))})
    return rows


def run_all(st: Settings, outdir: Path) -> dict:
    import csv
    outdir.mkdir(parents=True, exist_ok=True)
    seed = st.ref_seed
    n = st.toy_n
    V = 3
    # --- primary: 3-symbol first-order Markov target / different draft, length-3 sequences -----
    T1, D1 = make_rows(V, 1, seed=11), make_rows(V, 1, seed=23)
    prompt1 = [1]
    results, tables = {}, {}
    def go(key, **kw):
        r = run_chain(key, seed=seed, **kw)
        results[key] = {k: v for k, v in r.items() if not k.startswith("_")}
        tables[key] = _table(r)
        print(f"[toy] {key:34s} chi2={r['chi2']:.2f} dof={r['dof']} p={r['p_value']:.4g}  "
              f"acc/exam={r['accepted_over_examined']}", flush=True)
        return r

    primary = go("primary_correct_g2", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=3, gamma=2, n=n)
    wrong = go("negative_control_residual_is_p_g2", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=3,
               gamma=2, n=n, residual="p")
    go("target_only_reference", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=3, gamma=2, n=n,
       target_only=True)
    # --- extra coverage (smaller n) -------------------------------------------------------------
    n2 = max(n // 2, 1000)
    go("one_token_rounds_g1", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=3, gamma=1, n=n2)
    go("gamma_gt_remaining_g4", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=3, gamma=4, n=n2)
    go("fully_accepted_draft_eq_target_g2", T_rows=T1, D_rows=T1, order=1, prompt=prompt1, max_new=3, gamma=2, n=n2)
    go("single_token_cap_max_new1", T_rows=T1, D_rows=D1, order=1, prompt=prompt1, max_new=1, gamma=4, n=n2)
    # history-dependent (order-2) models: wrong rollback would change later distributions
    T2, D2 = make_rows(V, 2, seed=31), make_rows(V, 2, seed=47)
    go("order2_history_g3", T_rows=T2, D_rows=D2, order=2, prompt=[2, 1], max_new=3, gamma=3, n=n2)
    # EOS: symbol 3 terminates; sequences have variable length (<=4) and are truncated at the cap
    T3, D3 = make_rows(4, 1, seed=53, eos=3), make_rows(4, 1, seed=61, eos=3, p_eos=0.4)
    go("eos_variable_length_g2", T_rows=T3, D_rows=D3, order=1, prompt=[0], max_new=4, gamma=2, n=n2, eos=(3,))
    go("eos_variable_length_g4", T_rows=T3, D_rows=D3, order=1, prompt=[0], max_new=4, gamma=4, n=n2, eos=(3,))

    a = st.toy_alpha
    pc, pw = results["primary_correct_g2"], results["negative_control_residual_is_p_g2"]
    verdict = {
        "alpha": a,
        "primary_all_expected_counts_ge_10": pc["all_expected_ge_10"],
        "primary_correct_sampler_not_rejected": pc["p_value"] >= a,
        "negative_control_rejected": pw["p_value"] < a,
        "extra_tests_not_rejected": {k: v["p_value"] >= a for k, v in results.items()
                                     if k not in ("primary_correct_g2", "negative_control_residual_is_p_g2")},
    }
    verdict["PASS"] = bool(verdict["primary_correct_sampler_not_rejected"] and verdict["negative_control_rejected"]
                           and (pc["all_expected_ge_10"] or st.quick))
    report = {"settings": {"seed": seed, "n_primary": n, "n_extra": n2, "alpha": a}, "results": results,
              "verdict": verdict}
    save_json(outdir / "toy_sampler_report.json", report)
    for key, rows in tables.items():
        with open(outdir / f"joint_table_{key}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    try:
        _plot(primary, wrong, results, outdir / "toy_joint_distribution.png")
    except Exception as e:                          # plotting must never fail the test
        print("plot failed:", e)
    print("[toy] verdict:", verdict, flush=True)
    return report


def _plot(primary, wrong, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = sorted(primary["_exact"])
    x = np.arange(len(keys))
    n = primary["n"]
    fig, ax = plt.subplots(1, 1, figsize=(11, 3.8))
    ex = [primary["_exact"][k] for k in keys]
    ax.bar(x - 0.27, ex, 0.27, label="exact target joint", color="#4c78a8")
    ax.bar(x, [primary["_counts"].get(k, 0) / n for k in keys], 0.27,
           label=f"exact speculative sampler (p={results['primary_correct_g2']['p_value']:.2f})", color="#59a14f")
    ax.bar(x + 0.27, [wrong["_counts"].get(k, 0) / n for k in keys], 0.27,
           label=f"negative control: residual:=p (p={results['negative_control_residual_is_p_g2']['p_value']:.1e})",
           color="#e15759")
    ax.set_xticks(x); ax.set_xticklabels(["".join(map(str, k)) for k in keys], rotation=90, fontsize=7)
    ax.set_ylabel("probability"); ax.set_xlabel("emitted 3-token sequence"); ax.legend(fontsize=8)
    ax.set_title(f"Joint distribution of length-3 sequences ({n:,} fixed-seed samples)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
