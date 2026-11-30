"""Aggregation of every experiment into tables, figures and OUT/REPORT.md.

Everything is recomputed from the raw logs under OUT/, so the report can be regenerated at any time
(`python run_pa4.py analyze`).  Sections whose stage has not been run are skipped with a note.
"""
from __future__ import annotations

import json
import math
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .bench import BENCH, break_even_alpha, predicted_speedup
from .config import OUT, STUDENT_NAMES, Settings
from .utils import fmt_ci, load_json, paired_bootstrap, read_jsonl, save_json

FIG = OUT / "figures"
TAB = OUT / "tables"


# ============================================================================== small helpers
def md(df: pd.DataFrame, nd: int = 3) -> str:
    if df is None or len(df) == 0:
        return "_(empty)_\n"
    cols = list(df.columns)
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)


def _fig(name: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    return plt, FIG / name


def ci(a, stat, st: Settings, seed=6304):
    return paired_bootstrap(a, stat, n_boot=st.n_boot, seed=seed)


# ============================================================================== training section
def training_section(st: Settings) -> str:
    rows, curves, cost_rows = [], {}, []
    for m in ("off", "on"):
        for s in st.seeds:
            d = OUT / "distill" / f"{m}_{s}"
            if not (d / "summary.json").exists():
                continue
            sm = load_json(d / "summary.json")
            upd = pd.DataFrame(read_jsonl(d / "updates.jsonl"))
            curves[(m, s)] = upd
            c = sm["cost_seconds"]
            merge = load_json(d / "merge_stats.json") if (d / "merge_stats.json").exists() else {}
            cost_rows.append({"method": m, "seed": s,
                              "teacher_response_generation_s": c.get("teacher_response_generation", 0.0),
                              "student_rollout_generation_s": c.get("student_rollout_generation", 0.0),
                              "teacher_scoring_s": c.get("teacher_scoring", 0.0),
                              "student_fwd_bwd_s": c.get("student_forward_backward", 0.0),
                              "optimizer_s": c.get("optimizer_update", 0.0),
                              "merge_s": merge.get("merge_seconds", float("nan")),
                              "total_incl_offline_s": sm["total_cost_seconds_incl_offline_prep"] + merge.get("merge_seconds", 0.0)})
            rows.append({"method": m, "seed": s, "scored_math": sm["scored_tokens"]["math"],
                         "scored_short": sm["scored_tokens"]["short"], "optimizer_updates": sm["n_optimizer_updates"],
                         "skipped_updates": sm["skipped_or_overflowed_updates"], "presentations": sm["n_presentations"],
                         "truncated_at_quota": sm["n_truncated_at_quota"],
                         "mean_resp_len_math": sm["mean_response_len"]["math"], "mean_resp_len_short": sm["mean_response_len"]["short"],
                         "eos_terminated": sm["terminations"]["eos"], "length_terminated": sm["terminations"]["length"],
                         "KL_first5_updates": np.mean(sm["first5_updates_kl"]), "KL_last5_updates": np.mean(sm["last5_updates_kl"]),
                         "peak_gpu_gb": sm["peak_gpu_gb"], "adapter_params": sm["param_counts"]["adapter_trainable_params"],
                         "frozen_backbone_params": sm["param_counts"]["frozen_student_backbone_params"],
                         "teacher_params": sm["param_counts"]["teacher_params"]})
    if not rows:
        return "_Distillation stage has not been run._\n"
    t1, t2 = pd.DataFrame(rows), pd.DataFrame(cost_rows)
    save_table(t1, "distillation_summary"); save_table(t2, "distillation_cost")
    try:
        plt, p = _fig("distillation_curves.png")
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for (m, s), u in curves.items():
            sm_ = u["mean_kl"].rolling(10, min_periods=1).mean()
            ax[0].plot(u["scored_total"], sm_, label=f"{m}-policy seed {s}", ls="-" if m == "off" else "--")
            ax[1].plot(u["scored_total"], u["grad_norm"], label=f"{m} {s}", alpha=0.7)
        ax[0].set_xlabel("teacher-scored response tokens"); ax[0].set_ylabel("forward KL (nats/token, 10-update mean)")
        ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[1].set_xlabel("teacher-scored tokens"); ax[1].set_ylabel("grad norm (pre-clip)")
        ax[1].set_yscale("log")
        fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
    except Exception as e:
        print("curve plot failed", e)
    note = ("Training losses of the two methods are measured on *different* prefix distributions (teacher-sampled "
            "vs the student's own rollouts) and are therefore not directly comparable; compare methods on the common "
            "prefix banks below.\n")
    return ("### Distillation runs\n" + md(t1) + "\n### Cost breakdown (seconds)\n" + md(t2) + "\n" + note +
            "\n![curves](figures/distillation_curves.png)\n")


# ============================================================================== alignment section
def alignment_section(st: Settings) -> str:
    p = OUT / "alignment" / "records.pkl"
    if not p.exists():
        return "_Alignment stage has not been run._\n"
    from . import align
    df = pd.read_pickle(p)
    tabs = align.summarize(df, OUT / "alignment")
    s = "### Mean next-token alignment to the teacher (token-weighted; identical prefix IDs per bank)\n"
    t = tabs["by_bank_student"].merge(tabs["by_bank_student_n"], on=["bank", "student"])
    s += md(t, 4)
    s += "\n### By workload (domain)\n" + md(tabs["by_bank_student_domain"][tabs["by_bank_student_domain"]["bank"].isin(["teacher", "exact_spec_original_gamma4"])], 4)
    s += "\n### By response position bin\n" + md(tabs["by_bank_student_bin"][tabs["by_bank_student_bin"]["bank"].isin(["teacher", "exact_spec_original_gamma4"])], 4)
    disp = tabs["method_seed_dispersion"]
    keep = ["bank", "method"] + [c for c in disp.columns if c.endswith("_mean") or c.endswith("_std")]
    s += ("\n### Method level with training-seed dispersion (mean and std over the 2 training seeds; min/max in "
          "tables/alignment CSV)\n" + md(disp[keep][disp["bank"].isin(["teacher", "exact_spec_original_gamma4", "original_draft"])], 4))
    # paired bootstrap: on vs off per seed on the teacher bank + own-bank exposure
    rows = []
    for bank in [b for b in ("teacher", "exact_spec_original_gamma4", "original_draft") if b in set(df["bank"])]:
        for seed in st.seeds:
            a, b = f"on_{seed}", f"off_{seed}"
            if f"acc__{a}" in df and f"acc__{b}" in df:
                for ref in ("original",):
                    r1 = align.bootstrap_alignment(df, bank, a, b, "acc", st.n_boot)
                    r2 = align.bootstrap_alignment(df, bank, a, ref, "acc", st.n_boot)
                    r3 = align.bootstrap_alignment(df, bank, b, ref, "acc", st.n_boot)
                    rows += [{"bank": bank, "seed": seed, "contrast": "on - off", "d_expected_acceptance": fmt_ci(r1, 4)},
                             {"bank": bank, "seed": seed, "contrast": "on - original", "d_expected_acceptance": fmt_ci(r2, 4)},
                             {"bank": bank, "seed": seed, "contrast": "off - original", "d_expected_acceptance": fmt_ci(r3, 4)}]
    if rows:
        s += "\n### Paired bootstrap (over prompts) of expected one-token acceptance differences\n" + md(pd.DataFrame(rows))
    # student-distribution exposure matrix: evaluate each student on each other's frozen rollouts
    lf = align.long_format(df)
    own = lf[lf["bank"].str.startswith("own_")]
    if len(own):
        mat = own.groupby(["bank", "student"])[["acc", "fkl", "tv"]].mean().reset_index()
        save_table(mat, "own_rollout_exposure_matrix")
        s += "\n### Students evaluated on every student's own frozen rollouts (exposure test)\n" + md(mat, 4)
    try:
        plt, p = _fig("alignment_acc_by_bin.png")
        sub = lf[lf["bank"] == "teacher"] if "teacher" in set(lf["bank"]) else lf[lf["bank"] == lf["bank"].iloc[0]]
        g = sub.groupby(["bin", "student"])["acc"].mean().unstack()
        g = g.reindex(["1-16", "17-32", "33-64", "65-192"]).dropna(how="all")
        ax = g.plot(kind="bar", figsize=(8, 3.6)); ax.set_ylabel("expected one-token acceptance (1-TV)")
        ax.set_title("Alignment to teacher by response-position bin (teacher bank)")
        ax.figure.tight_layout(); ax.figure.savefig(p, dpi=140); plt.close(ax.figure)
        s += "\n![alignment](figures/alignment_acc_by_bin.png)\n"
    except Exception as e:
        print("align plot failed", e)
    cc = OUT / "alignment" / "consistency_check.json"
    if cc.exists():
        c = load_json(cc)
        pit = pd.DataFrame([{"bank": b, **v} for b, v in c["pit_ks"].items()])
        s += ("\n### Distributional consistency: randomized-PIT KS test of saved prefixes against the exact target law\n"
              "Tokens drawn from the target conditional have i.i.d. U(0,1) PIT values; "
              "`uniform_not_rejected_at_0.01` should be True for banks that sample the target law.\n" + md(pit, 4))
        if "spec_minus_teacher_bootstrap" in c["alignment_original_draft"]:
            d = c["alignment_original_draft"]["spec_minus_teacher_bootstrap"]
            s += "\nOriginal-draft alignment, exact-speculative bank minus teacher bank (bootstrap over prompts):\n" + md(
                pd.DataFrame([{"metric": k, **v} for k, v in d.items()]), 4)
    return s


# ============================================================================== benchmark section
def _arr(d: pd.DataFrame, mode: str, cols, order) -> dict:
    g = d[d["mode"] == mode].groupby("prompt_id")[cols].sum().reindex(order)
    return {c: g[c].values.astype(float) for c in cols}


def _pairs(runs: pd.DataFrame, draft: str, gamma: int, order) -> dict:
    d = runs[(runs["draft"] == draft) & (runs["gamma"] == gamma)]
    sp = _arr(d, "spec", ["n_new", "t_total", "t_decode", "accepted", "examined", "proposed", "rounds",
                          "target_passes", "draft_passes"], order)
    tg = _arr(d, "target", ["n_new", "t_total", "t_decode"], order)
    return {"s": sp, "t": tg}


def _S(ns, ts, nt, tt):
    return (ns.sum() / ts.sum()) / (nt.sum() / tt.sum())


def bench_section(st: Settings) -> str:
    path = BENCH / "runs.jsonl"
    if not path.exists():
        return "_Benchmark stage has not been run._\n"
    runs = pd.DataFrame(read_jsonl(path))
    cost = load_json(BENCH / "step_costs.json") if (BENCH / "step_costs.json").exists() else None
    out = ""
    for stage in ("baseline", "final"):
        prim = runs[(runs["stage"] == stage) & (runs["block"] == "primary")]
        if prim.empty:
            continue
        order = sorted(prim["prompt_id"].unique())
        drafts = [d for d in STUDENT_NAMES if d in set(prim["draft"])]
        rows, store = [], {}
        for dn in drafts:
            for g in st.gammas:
                if prim[(prim["draft"] == dn) & (prim["gamma"] == g)].empty:
                    continue
                P = _pairs(prim, dn, g, order); store[(dn, g)] = P
                s_, t_ = P["s"], P["t"]
                a_ci = ci([s_["accepted"], s_["examined"]], lambda a, e: a.sum() / max(e.sum(), 1), st)
                ap_ci = ci([s_["accepted"], s_["proposed"]], lambda a, e: a.sum() / max(e.sum(), 1), st)
                S_ci = ci([s_["n_new"], s_["t_total"], t_["n_new"], t_["t_total"]], _S, st)
                Sd_ci = ci([s_["n_new"], s_["t_decode"], t_["n_new"], t_["t_decode"]], _S, st)
                pr_ci = ci([s_["n_new"], s_["t_total"], t_["n_new"], t_["t_total"]],
                           lambda ns, ts, nt, tt: np.mean((ns / ts) / (nt / tt)), st)
                rows.append({"draft": dn, "gamma": g, "accepted/examined": fmt_ci(a_ci), "accepted/proposed": fmt_ci(ap_ci),
                             "mean_accepted_prefix/verif": s_["accepted"].sum() / s_["rounds"].sum(),
                             "target_passes/out_tok": s_["target_passes"].sum() / s_["n_new"].sum(),
                             "draft_passes/out_tok": s_["draft_passes"].sum() / s_["n_new"].sum(),
                             "tok/s target-only": t_["n_new"].sum() / t_["t_total"].sum(),
                             "tok/s speculative": s_["n_new"].sum() / s_["t_total"].sum(),
                             "speedup S (agg, incl. prefill)": fmt_ci(S_ci), "speedup S (decode only)": fmt_ci(Sd_ci),
                             "mean per-prompt ratio": fmt_ci(pr_ci),
                             "_S": S_ci["estimate"], "_Sd": Sd_ci["estimate"], "_alpha": a_ci["estimate"]})
        main = pd.DataFrame(rows)
        save_table(main.drop(columns=[c for c in main.columns if c.startswith("_")]), f"bench_main_{stage}")
        out += f"\n### Speculative decoding vs adjacent target-only ({stage} stage; 95% paired bootstrap over prompts)\n"
        out += md(main.drop(columns=[c for c in main.columns if c.startswith("_")]))

        if stage == "final":
            out += _paired_comparisons(st, store, drafts, order)
            out += _breakdowns(st, prim, order, drafts)
            out += _model_vs_measured(st, main, cost, drafts)
            out += _speed_figure(main)
    out += _phases(st, runs)
    out += _diag64(st, runs)
    out += _memory(st, runs)
    out += _eos(st, runs)
    out += _costs_section(cost)
    out += _amortized(st, runs)
    return out


def _paired_comparisons(st, store, drafts, order) -> str:
    rows = []
    def Sarr(P):
        return [P["s"]["n_new"], P["s"]["t_total"], P["t"]["n_new"], P["t"]["t_total"]]
    for g in st.gammas:
        contrasts = []
        for seed in st.seeds:
            contrasts += [(f"on_{seed}", f"off_{seed}"), (f"on_{seed}", "original"), (f"off_{seed}", "original")]
        for a, b in contrasts:
            if (a, g) in store and (b, g) in store:
                A, B = store[(a, g)], store[(b, g)]
                dS = ci(Sarr(A) + Sarr(B), lambda *x: _S(*x[:4]) - _S(*x[4:]), st)
                dA = ci([A["s"]["accepted"], A["s"]["examined"], B["s"]["accepted"], B["s"]["examined"]],
                        lambda a1, e1, a2, e2: a1.sum() / e1.sum() - a2.sum() / e2.sum(), st)
                rows.append({"gamma": g, "contrast": f"{a} - {b}", "dSpeedup": fmt_ci(dS), "dAcceptance": fmt_ci(dA)})
        # pooled over the two training seeds
        for m1, m2 in (("on", "off"), ("on", "original"), ("off", "original")):
            def names(m):
                return ["original"] if m == "original" else [f"{m}_{s}" for s in st.seeds]
            if all((n, g) in store for n in names(m1) + names(m2)):
                arrs, idx = [], {}
                for n in names(m1) + names(m2):
                    idx[n] = len(arrs); arrs += Sarr(store[(n, g)])
                def stat(*x, n1=names(m1), n2=names(m2), idx=idx):
                    f = lambda nm: _S(*x[idx[nm]: idx[nm] + 4])
                    return np.mean([f(n) for n in n1]) - np.mean([f(n) for n in n2])
                dS = ci(arrs, stat, st)
                rows.append({"gamma": g, "contrast": f"{m1} (seed-mean) - {m2} (seed-mean)", "dSpeedup": fmt_ci(dS), "dAcceptance": ""})
    df = pd.DataFrame(rows)
    save_table(df, "bench_paired_contrasts")
    return "\n### Paired contrasts (same prompts; difference of speedups / acceptance)\n" + md(df)


def _breakdowns(st, prim, order, drafts) -> str:
    out = ""
    # by domain
    rows = []
    for dom in sorted(prim["domain"].unique()):
        d = prim[prim["domain"] == dom]
        o = sorted(d["prompt_id"].unique())
        for dn in drafts:
            for g in st.gammas:
                if d[(d["draft"] == dn) & (d["gamma"] == g)].empty:
                    continue
                P = _pairs(d, dn, g, o)
                s_, t_ = P["s"], P["t"]
                rows.append({"domain": dom, "draft": dn, "gamma": g, "n_prompts": len(o),
                             "accepted/examined": s_["accepted"].sum() / max(1, s_["examined"].sum()),
                             "speedup S": _S(s_["n_new"], s_["t_total"], t_["n_new"], t_["t_total"]),
                             "mean_out_tokens": s_["n_new"].sum() / (len(o) * max(1, prim["rep"].nunique()))})
    t = pd.DataFrame(rows); save_table(t, "bench_by_domain")
    out += "\n### By workload\n" + md(t)
    # by actual output-length bin (bin = target-only mean output length of the prompt, draft-independent)
    tg = prim[prim["mode"] == "target"].groupby("prompt_id")["n_new"].mean()
    bins = pd.cut(tg, [0, 4, 16, 63, 1e9], labels=["1-4", "5-16", "17-63", "64 (cap)"])
    rows = []
    for b in bins.cat.categories:
        ps = list(tg.index[bins == b])
        if not ps:
            continue
        d = prim[prim["prompt_id"].isin(ps)]
        for dn in drafts:
            for g in st.gammas:
                if d[(d["draft"] == dn) & (d["gamma"] == g)].empty:
                    continue
                P = _pairs(d, dn, g, sorted(ps)); s_, t_ = P["s"], P["t"]
                rows.append({"output_len_bin": b, "n_prompts": len(ps), "draft": dn, "gamma": g,
                             "accepted/examined": s_["accepted"].sum() / max(1, s_["examined"].sum()),
                             "speedup S": _S(s_["n_new"], s_["t_total"], t_["n_new"], t_["t_total"])})
    t = pd.DataFrame(rows); save_table(t, "bench_by_length_bin")
    out += "\n### By output-length bin (prompt binned by its target-only mean length)\n" + md(t)
    return out


def _cost_ratios(cost, dn, g):
    """(c, v_gamma) from isolated step timings, averaged over the measured context lengths."""
    if cost is None or dn not in cost["draft_step"]:
        return None, None
    Ls = [str(L) for L in cost["lengths"]]
    ts = np.mean([cost["target_step"][L]["median"] for L in Ls])
    ds = np.mean([cost["draft_step"][dn][L]["median"] for L in Ls])
    vs = np.mean([cost["target_verify"][f"{g}|{L}"]["median"] for L in Ls])
    return ds / ts, vs / ts


def _model_vs_measured(st, main, cost, drafts) -> str:
    if cost is None:
        return "\n_Step-cost measurements not available -> no cost-model comparison._\n"
    rows = []
    for _, r in main.iterrows():
        c, v = _cost_ratios(cost, r["draft"], r["gamma"])
        if c is None:
            continue
        a = r["_alpha"]
        be = break_even_alpha(int(r["gamma"]), c, v)
        rows.append({"draft": r["draft"], "gamma": r["gamma"], "c (draft/target step)": c, "v_gamma (verify/step)": v,
                     "alpha_hat": a, "projected S_hat": predicted_speedup(a, int(r["gamma"]), c, v),
                     "measured S (decode-only)": r["_Sd"], "measured S (incl prefill)": r["_S"],
                     "break-even alpha": "none" if be is None else be, "alpha_hat > break-even": (be is not None and a > be)})
    t = pd.DataFrame(rows); save_table(t, "bench_model_vs_measured")
    return ("\n### Cost model: projected vs measured speedup, break-even acceptance\n"
            "S_hat = (1 + sum_j alpha^j) / (gamma*c + v_gamma) with alpha_hat = accepted/examined. v_gamma = cost of the "
            "(gamma+1)-token target verification pass / one target decode step. The projection excludes EOS, "
            "variable-prefix acceptance, prefill, sampling and host overhead.\n" + md(t))


def _speed_figure(main) -> str:
    try:
        plt, p = _fig("speedup.png")
        fig, ax = plt.subplots(1, 1, figsize=(8, 3.6))
        gs = sorted(main["gamma"].unique()); dn = list(dict.fromkeys(main["draft"]))
        w = 0.8 / max(1, len(dn))
        for i, d in enumerate(dn):
            ys = [main[(main["draft"] == d) & (main["gamma"] == g)]["_S"].values[0] for g in gs]
            ax.bar(np.arange(len(gs)) + i * w, ys, w, label=d)
        ax.axhline(1.0, color="k", lw=0.8); ax.set_xticks(np.arange(len(gs)) + 0.4 - w / 2); ax.set_xticklabels([f"gamma={g}" for g in gs])
        ax.set_ylabel("measured speedup vs target-only"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig)
        return "\n![speedup](figures/speedup.png)\n"
    except Exception as e:
        print("speed fig failed", e); return ""


def _phases(st, runs) -> str:
    pr = runs[(runs["stage"] == "final") & (runs["block"] == "profile") & (runs["mode"] == "spec")]
    if pr.empty:
        pr = runs[(runs["block"] == "profile") & (runs["mode"] == "spec")]
    if pr.empty:
        return ""
    rows = []
    for (dn, g), d in pr.groupby(["draft", "gamma"]):
        ph = pd.DataFrame(list(d["phase"]))
        tot_dec, tot_pre = d["t_decode"].sum(), d["t_prefill"].sum()
        rounds = d["rounds"].sum()
        host = d["host_overhead"].sum()
        rows.append({"draft": dn, "gamma": g, "rounds": int(rounds),
                     "draft_proposal_ms/round": 1e3 * ph["draft"].sum() / rounds, "target_verify_ms/round": 1e3 * ph["verify"].sum() / rounds,
                     "accept_residual_ms/round": 1e3 * ph["accept"].sum() / rounds, "rollback_ms/round": 1e3 * ph["rollback"].sum() / rounds,
                     "host_overhead_ms/round": 1e3 * host / rounds, "prefill_s_total": tot_pre,
                     "frac_draft": ph["draft"].sum() / tot_dec, "frac_verify": ph["verify"].sum() / tot_dec,
                     "frac_accept": ph["accept"].sum() / tot_dec, "frac_rollback": ph["rollback"].sum() / tot_dec})
    t = pd.DataFrame(rows); save_table(t, "bench_phase_decomposition")
    return ("\n### Per-round time decomposition (separate synchronized profile pass; timers perturb absolute speed)\n" + md(t))


def _diag64(st, runs) -> str:
    d = runs[(runs["block"] == "diag64") & (runs["stage"] == "final")]
    if d.empty:
        return ""
    order = sorted(d["prompt_id"].unique()); rows = []
    for dn in [x for x in STUDENT_NAMES if x in set(d["draft"])]:
        for g in st.gammas:
            if d[(d["draft"] == dn) & (d["gamma"] == g)].empty:
                continue
            P = _pairs(d, dn, g, order); s_, t_ = P["s"], P["t"]
            S_ci = ci([s_["n_new"], s_["t_total"], t_["n_new"], t_["t_total"]], _S, st)
            rows.append({"draft": dn, "gamma": g, "n_prompts": len(order), "accepted/examined": s_["accepted"].sum() / max(1, s_["examined"].sum()),
                         "speedup S (EOS ignored, exactly 64 tok)": fmt_ci(S_ci)})
    t = pd.DataFrame(rows); save_table(t, "bench_fixed64_diag")
    return "\n### Fixed-64-token math diagnostic (EOS ignored for timing only)\n" + md(t)


def _memory(st, runs) -> str:
    p = BENCH / "blocks.jsonl"
    if not p.exists():
        return ""
    b = pd.DataFrame(read_jsonl(p))
    b = b[(b["stage"] == "final") & (b["kind"] == "primary")]
    s = "\n### Peak allocated GPU memory (GB)\n"
    if (BENCH / "target_only_memory.json").exists():
        tm = load_json(BENCH / "target_only_memory.json")
        s += f"Target only (no draft resident): peak {tm['target_only_peak_allocated_gb']:.2f} GB (weights {tm['target_weights_gb']:.2f} GB).\n\n"
    if len(b):
        t = b.groupby(["draft", "gamma"])["peak_allocated_gb"].max().reset_index(); save_table(t, "bench_memory")
        s += md(t)
    return s


def _eos(st, runs) -> str:
    d = runs[(runs["stage"] == "final") & (runs["block"] == "primary") & (runs["mode"] == "spec")]
    if d.empty:
        return ""
    t = d.groupby(["domain"]).agg(runs=("eos", "size"), eos_frac=("eos", "mean"), truncated_at_cap=("truncated", "mean"),
                                  mean_new_tokens=("n_new", "mean")).reset_index()
    save_table(t, "bench_eos_truncation")
    return "\n### EOS / truncation frequency (speculative runs, 64-token cap)\n" + md(t)


def _costs_section(cost) -> str:
    if cost is None:
        return ""
    rows = []
    for L in cost["lengths"]:
        r = {"context_len": L, "target_step_ms": 1e3 * cost["target_step"][str(L)]["median"]}
        for g in (2, 4):
            if f"{g}|{L}" in cost["target_verify"]:
                r[f"target_verify_{g+1}tok_ms"] = 1e3 * cost["target_verify"][f"{g}|{L}"]["median"]
        for dn, v in cost["draft_step"].items():
            r[f"draft_step_ms[{dn}]"] = 1e3 * v[str(L)]["median"]
        for dn, v in cost["unmerged_adapter_step"].items():
            if "error" not in v:
                r[f"UNMERGED_adapter_step_ms[{dn}]"] = 1e3 * v[str(L)]["median"]
        rows.append(r)
    t = pd.DataFrame(rows); save_table(t, "isolated_step_costs")
    return "\n### Isolated decode-step costs (median, cached context of the given length)\n" + md(t)


def _amortized(st, runs) -> str:
    cdf = OUT / "tables" / "distillation_cost.csv"
    prim = runs[(runs["stage"] == "final") & (runs["block"] == "primary")]
    if not cdf.exists() or prim.empty:
        return ""
    cost = pd.read_csv(cdf)
    rows = []
    def mean_t(dn, g, mode):
        d = prim[(prim["draft"] == dn) & (prim["gamma"] == g) & (prim["mode"] == mode)]
        return d.groupby("prompt_id")["t_total"].mean().mean() if len(d) else float("nan")
    for _, r in cost.iterrows():
        dn = f"{r['method']}_{int(r['seed'])}"
        for g in st.gammas:
            t_sp, t_o, t_tg = mean_t(dn, g, "spec"), mean_t("original", g, "spec"), mean_t(dn, g, "target")
            if any(math.isnan(x) for x in (t_sp, t_o, t_tg)):
                continue
            sav_o, sav_t = t_o - t_sp, t_tg - t_sp
            up = r["total_incl_offline_s"]
            rows.append({"student": dn, "gamma": g, "upfront_cost_s": up, "mean_request_s_target_only": t_tg,
                         "mean_request_s_original_draft_spec": t_o, "mean_request_s_this_student_spec": t_sp,
                         "saving_vs_original_draft_s/request": sav_o,
                         "break_even_requests_vs_original": (up / sav_o) if sav_o > 0 else "never (no saving)",
                         "saving_vs_target_only_s/request": sav_t,
                         "break_even_requests_vs_target_only": (up / sav_t) if sav_t > 0 else "never (slower than target-only)"})
    t = pd.DataFrame(rows); save_table(t, "amortized_cost")
    return ("\n### Deployment break-even (upfront distillation + merging cost / measured per-request saving)\n"
            "Per-request time is the mean over the 120 evaluation prompts at the 64-token cap; real deployments with other "
            "prompt mixes will differ. 'never' means the measured saving is not positive.\n" + md(t, 1))


# ============================================================================== sampler + QA sections
def sampler_section() -> str:
    s = ""
    p = OUT / "sampler_tests" / "toy_sampler_report.json"
    if p.exists():
        r = load_json(p)
        rows = [{"test": k, "gamma": v["gamma"], "n": v["n"], "chi2": v["chi2"], "dof": v["dof"], "p_value": v["p_value"],
                 "min_expected": v["min_expected_count"], "acc/examined": v["accepted_over_examined"]}
                for k, v in r["results"].items()]
        s += "### Toy Markov chi-square (exact joint vs empirical)\n" + md(pd.DataFrame(rows), 4)
        s += f"\nVerdict: `{json.dumps(r['verdict'])}`\n\n![toy](figures/toy_joint_distribution.png)\n"
        import shutil
        FIG.mkdir(parents=True, exist_ok=True)
        src = OUT / "sampler_tests" / "toy_joint_distribution.png"
        if src.exists():
            shutil.copy(src, FIG / "toy_joint_distribution.png")
    p = OUT / "sampler_tests" / "real_model_sampler_tests.json"
    if p.exists():
        r = load_json(p)
        s += (f"\n### Real-model sampler checks: **{'PASS' if r['PASS'] else 'FAIL'}**\n"
              f"- tokenizer/template mismatches: {r['tokenizer']['chat_template_id_mismatches']}; vocab equal: {r['tokenizer']['vocab_equal']}\n"
              f"- self-draft acceptance {r['self_draft']['accepted_over_examined']:.4f} "
              f"({r['self_draft']['fully_accepted_rounds']}/{r['self_draft']['rounds']} fully accepted rounds)\n"
              f"- cap truncation exact: {r['truncation']['all_exact_cap']}; no token after EOS: {r['eos']['all_no_token_after_eos']}; "
              f"padded batch == single decoding (first tokens): {r['padded_batch_vs_single']['all_first_tokens_equal']}\n")
        s += (f"max TV split-prefill {r['split_prefill']['max_tv']:.2e}; rollback consistency max TV target "
              f"{r['rollback_consistency']['max_target_tv']:.2e}, draft {r['rollback_consistency']['max_draft_tv']:.2e}.\n")
    return s or "_Sampler tests have not been run._\n"


def qa_section(st) -> str:
    p = OUT / "qa" / "results.jsonl"
    if not p.exists():
        return "_QA stage has not been run._\n"
    from .evalqa import summarize_qa
    t = summarize_qa(st)
    t["accuracy"] = [f"{a:.3f} [{l:.3f}, {h:.3f}]" for a, l, h in zip(t["accuracy"], t["acc_lo"], t["acc_hi"])]
    t = t.drop(columns=["acc_lo", "acc_hi"])
    return ("Standalone model quality (NOT speculative output). Math = final-answer accuracy at the 512-token cap; "
            "short = exact match at the 32-token cap.\n" + md(t))


def continuations_section(st: Settings, k: int = 2) -> str:
    """Matched-prompt continuations (greedy decoding, same prompt for every model) that illustrate
    trade-offs: prompts where the distilled students and the original draft disagree in correctness."""
    p = OUT / "qa" / "results.jsonl"
    if not p.exists():
        return ""
    df = pd.DataFrame(read_jsonl(p))
    g = df[df["mode"] == "greedy"]
    if g.empty:
        return ""
    models = [m for m in ("teacher", "original", "off_6304", "on_6304", "off_6305", "on_6305") if m in set(g["model"])]
    piv = g.pivot_table(index="prompt_id", columns="model", values="correct", aggfunc="first")
    dom = g.drop_duplicates("prompt_id").set_index("prompt_id")["domain"]
    picks = []
    def pick(mask, label, n):
        ids = list(piv.index[mask])[:n]
        picks.extend((label, i) for i in ids)
    if "original" in piv and "on_6304" in piv and "off_6304" in piv:
        d = dom.reindex(piv.index)
        pick(((piv["original"] == 1) & (piv["on_6304"] == 0)).values & (d == "math").values, "math: original correct, on-policy (6304) wrong", k)
        pick(((piv["original"] == 0) & (piv["on_6304"] == 1)).values & (d == "math").values, "math: original wrong, on-policy (6304) correct", k)
        pick(((piv["off_6304"] == 1) & (piv["on_6304"] == 0)).values & (d == "math").values, "math: off-policy correct, on-policy wrong", 1)
        pick(((piv["original"] == 1) & (piv["on_6304"] == 0)).values & (d != "math").values, "short-form: original correct, on-policy wrong", k)
        pick(((piv["original"] == 0) & (piv["on_6304"] == 1)).values & (d == "short_shifted").values, "short-form (shifted template): original wrong, on-policy correct", k)
    trunc = g[(g["domain"] == "math") & (g["truncated"]) & (g["model"] == "original")]["prompt_id"].unique()[:1]
    picks.extend(("math: original draft hit the 512-token cap (truncated, unextractable)", i) for i in trunc)
    if not picks:
        return "\n_No prompts with differing correctness between models were found._\n"
    prompts = {p_.pid: p_.text for p_ in __import__("pa4.data", fromlist=["x"]).test_prompts(st)}
    out = ["\n### Matched-prompt continuations (greedy, identical prompt for every model)\n"]
    for label, pid in picks:
        out.append(f"\n**{label}** - `{pid}`  \nPrompt: {prompts.get(pid, '')[:300]}  \nGold: `{g[g['prompt_id']==pid]['gold'].iloc[0]}`\n")
        for m in models:
            r = g[(g["prompt_id"] == pid) & (g["model"] == m)].iloc[0]
            txt = r["response"].replace("\n", " ")[:420]
            out.append(f"- *{m}* (correct={bool(r['correct'])}, tokens={r['n_tokens']}, truncated={bool(r['truncated'])}): {txt}")
    return "\n".join(out) + "\n"


# ============================================================================== report
def make_report(st: Settings) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    parts = [f"# PA4 Task 3 - policy distillation and speculative decoding: results\n\n"
             f"_quick/smoke-test settings: {st.quick}_  (a quick run is NOT a result)\n"]
    from .utils import env_record
    env = env_record()
    if (OUT / "env.json").exists():
        old = load_json(OUT / "env.json")
        env.update({k: v for k, v in old.items() if k in ("eos_ids", "checkpoints_dir")})
        stt = old.get("settings", {})
    else:
        stt = st.__dict__
    save_json(OUT / "env.json", dict(env, settings=stt))
    hf = env.pop("hf_revisions", None)
    lines = [f"- **{k}**: {v}" for k, v in env.items()]
    if hf:
        lines.append("- **HF commit SHAs**: " + ", ".join(f"{k}={v[:10]}" for k, v in hf.items()))
    lines.append("- **fixed settings**: " + json.dumps({k: v for k, v in stt.items()}, default=str))
    parts.append("## Environment\n" + "\n".join(lines) + "\n")
    for title, fn in (("1. Sampler correctness", sampler_section), ("2/3/4. Distillation", lambda: training_section(st)),
                      ("5. Distribution alignment on common prefixes", lambda: alignment_section(st)),
                      ("6/7. Speculative execution and cost", lambda: bench_section(st)),
                      ("7. Standalone answer quality", lambda: qa_section(st) + continuations_section(st))):
        try:
            body = fn()
        except Exception:
            body = "_section failed:_\n```\n" + traceback.format_exc() + "\n```\n"
        parts.append(f"\n## {title}\n{body}")
    dis = OUT / "alignment" / "prefix_disagreements.md"
    if dis.exists():
        parts.append("\n## Aligned prefix-level disagreements\n" + dis.read_text())
    path = OUT / "REPORT.md"
    path.write_text("\n".join(parts))
    return path
