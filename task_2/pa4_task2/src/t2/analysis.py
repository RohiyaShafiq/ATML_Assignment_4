"""Aggregate results into tables/figures and write REPORT.md (numbers only come from files in outputs/)."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
from .config import OUT, Settings
from .mqar_data import COMBOS, REGIMES, load_eval
from .mqar_train import BOUT, KINDS
from .utils import load_json, md, paired_bootstrap, fmt_ci, save_json

RDIR = OUT / "report"


def partB_tables(st: Settings):
    runs = [load_json(p) for p in sorted((BOUT / "runs").glob("*_s*.json")) if not p.name.endswith("correct.json")]
    rows = []
    for r in runs:
        for t in r["test"]:
            rows.append({"kind": r["kind"], "seed": r["seed"], "params": r["params"], **t})
    df = pd.DataFrame(rows); RDIR.mkdir(parents=True, exist_ok=True); df.to_csv(RDIR / "B_test_per_seed.csv", index=False)
    g = df.groupby(["kind", "regime", "K"])
    agg = g.agg(query_acc_mean=("query_acc", "mean"), query_acc_sd=("query_acc", "std"), seq_acc_mean=("seq_acc", "mean"),
                seeds=("seed", "nunique")).reset_index()
    agg.to_csv(RDIR / "B_test_summary.csv", index=False)
    pivot = agg.pivot_table(index=["regime", "K"], columns="kind", values="query_acc_mean")
    pivot.to_csv(RDIR / "B_query_acc_pivot.csv")
    dist_cols = [c for c in df.columns if c.startswith("acc_d")]
    df.groupby(["kind", "regime"])[dist_cols].mean().to_csv(RDIR / "B_acc_by_distance.csv")
    # paired bootstrap over test sequences (per-sequence query accuracy averaged across seeds)
    test = load_eval("test", st.n_test); lab = test["labels"]; m = lab >= 0
    per = {}
    for kind in {r["kind"] for r in runs}:
        arrs = [np.load(BOUT / "runs" / f"{kind}_s{s}_testcorrect.npz")["correct"] for s in st.seeds
                if (BOUT / "runs" / f"{kind}_s{s}_testcorrect.npz").exists()]
        if arrs: per[kind] = np.mean([(a & m).sum(1) / m.sum(1) for a in arrs], 0)
    out = []
    for a, b in (("b3", "window"), ("b3", "dense"), ("dense", "window"), ("b3", "linear"), ("b3", "sparse")):
        if a in per and b in per:
            for r_i, reg in enumerate(REGIMES):
                sel = test["regime"] == r_i
                s = paired_bootstrap([per[a][sel], per[b][sel]], lambda x, y: (x - y).mean(), st.n_boot, 6304)
                out.append({"A": a, "B": b, "regime": reg, "diff": s["estimate"], "lo": s["lo"], "hi": s["hi"], "n_seq": int(sel.sum())})
    pd.DataFrame(out).to_csv(RDIR / "B_paired_bootstrap.csv", index=False)
    curve = pd.DataFrame([{"kind": r["kind"], "seed": r["seed"], "step": h["step"], "dev_mean_query_acc": h["dev_mean_query_acc"]}
                          for r in runs for h in r["dev_history"]])
    curve.to_csv(RDIR / "B_dev_curves.csv", index=False)
    return df, agg, pivot, pd.DataFrame(out), curve


def figures(st):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    RDIR.mkdir(parents=True, exist_ok=True)
    try:
        agg = pd.read_csv(RDIR / "B_test_summary.csv"); fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
        for i, reg in enumerate(REGIMES):
            for kind in KINDS:
                s = agg[(agg.kind == kind) & (agg.regime == reg)].sort_values("K")
                if len(s): ax[i].errorbar(s.K, s.query_acc_mean, s.query_acc_sd.fillna(0), marker="o", label=kind, capsize=3)
            ax[i].set_title(f"regime={reg}"); ax[i].set_xlabel("K"); ax[i].set_xticks([4, 8, 16]); ax[i].axhline(1 / 64, ls=":", c="gray")
        ax[0].set_ylabel("test query accuracy"); ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(RDIR / "B_accuracy.png", dpi=130); plt.close(fig)
        sw = pd.read_csv(BOUT / "sweep.csv"); sw = sw[sw.status == "ok"]; fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for kind in KINDS:
            s = sw[sw.kind == kind]
            ax[0].plot(s["T"], s.median_ms, marker="o", label=kind); ax[1].plot(s["T"], s.peak_alloc_mb, marker="o"); ax[2].plot(s["T"], s.state_bytes_fp16 / 1024, marker="o")
        for a, t in zip(ax, ("forward latency (ms, B=1)", "peak allocated MB", "attention state/cache KiB (fp16)")):
            a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(t); a.set_xlabel("T")
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(RDIR / "B_sweep.png", dpi=130); plt.close(fig)
    except Exception as e: print("[report] part B figures skipped:", e)
    try:
        acc = pd.read_csv(OUT / "partC" / "accuracy.csv"); fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.bar(acc.method, acc.accuracy, yerr=[acc.accuracy - acc.ci_lo, acc.ci_hi - acc.accuracy], capsize=3)
        ax.set_ylabel("exact-match accuracy"); plt.xticks(rotation=25, ha="right"); fig.tight_layout(); fig.savefig(RDIR / "C_accuracy.png", dpi=130); plt.close(fig)
    except Exception as e: print("[report] part C figure skipped:", e)
    try:
        b = pd.read_csv(OUT / "partA" / "benchmark.csv"); b = b[(b.status == "ok") & (b.phase == "forward") & (b.dtype == b.dtype.iloc[0])]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for m, s in b.groupby("method"):
            ax[0].plot(s.L, s.median_ms, marker="o", label=m); ax[1].plot(s.L, s.peak_alloc_mb, marker="o")
        for a, t in zip(ax, ("forward median ms", "peak allocated MB")): a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(t); a.set_xlabel("L")
        ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(RDIR / "A_benchmark.png", dpi=130); plt.close(fig)
    except Exception as e: print("[report] part A figure skipped:", e)


def _read(p):
    try: return pd.read_csv(p)
    except Exception: return None


def build_report(st: Settings):
    RDIR.mkdir(parents=True, exist_ok=True); L = []
    A = L.append
    A("# PA4 Task 2 - Efficient Attention and Context Memory: results\n")
    A(f"*Generated from files in `outputs/`. quick_mode={st.quick}* " + ("**(QUICK smoke-test numbers: not reportable)**\n" if st.quick else "\n"))
    # ---- A
    A("\n## Part A - attention operators\n")
    ca = _read(OUT / "partA" / "correctness.csv")
    if ca is not None:
        ok = ca[ca.status == "ok"]
        A("Worst-case error vs the FP32 dense reference (max over L), per dtype/method:\n")
        t = ok.groupby(["dtype", "method"])[["out_max_abs", "out_rel_l2", "dQ_rel_l2", "dK_rel_l2", "dV_rel_l2"]].max().reset_index()
        A(md(t)); un = ca[ca.status != "ok"][["dtype", "L", "method", "status"]].drop_duplicates(["dtype", "method", "status"])
        if len(un): A("\nUnavailable / failed configurations (reported, not hidden):\n"); A(md(un))
    ed = OUT / "partA" / "causality_edge_cases.json"
    if ed.exists():
        e = load_json(ed); A("\nCausality (change of past outputs when future K/V are replaced; must be 0):\n"); A(md(pd.DataFrame(e["causality"])))
        A("\nEdge cases:\n"); A(md(pd.DataFrame(e["edge_cases"])))
    bm = _read(OUT / "partA" / "benchmark.csv")
    if bm is not None:
        ok = bm[bm.status == "ok"]
        A("\nBenchmark (B=2,H=4,d=64; median of timed reps after warm-up; CUDA events; peak memory = torch.cuda.max_memory_allocated). Forward:\n")
        A(md(ok[ok.phase == "forward"].pivot_table(index=["dtype", "L"], columns="method", values="median_ms").round(3).reset_index()))
        A("\nForward+backward:\n"); A(md(ok[ok.phase == "forward+backward"].pivot_table(index=["dtype", "L"], columns="method", values="median_ms").round(3).reset_index()))
        A("\nPeak allocated MB (forward):\n"); A(md(ok[ok.phase == "forward"].pivot_table(index=["dtype", "L"], columns="method", values="peak_alloc_mb").round(1).reset_index()))
        A("\nDispatched backend of `sdpa_auto`:\n"); A(md(ok[(ok.method == "sdpa_auto") & (ok.phase == "forward")][["dtype", "L", "auto_sdpa_backend"]]))
        bad = bm[bm.status != "ok"]
        if len(bad): A("\nFailed/OOM/unsupported cases:\n"); A(md(bad[["dtype", "L", "method", "phase", "status"]].drop_duplicates()))
    # ---- B
    A("\n## Part B - MQAR\n")
    if (BOUT / "runs").exists() and list((BOUT / "runs").glob("*_s*.json")):
        df, agg, piv, pb, curve = partB_tables(st)
        A(f"Test query accuracy, mean over {df.seed.nunique()} seeds (per-seed values, SDs and per-distance accuracies in `report/*.csv`):\n"); A(md(piv.round(3).reset_index()))
        A("\nPer-seed SD of query accuracy:\n"); A(md(agg.pivot_table(index=["regime", "K"], columns="kind", values="query_acc_sd").round(3).reset_index()))
        A("\nPaired bootstrap over test sequences (mean per-sequence query-accuracy difference, 95% CI):\n"); A(md(pb.round(3)))
        A("\nAccuracy by query distance (mean over K & seeds):\n"); A(md(pd.read_csv(RDIR / "B_acc_by_distance.csv").round(3)))
        pj = BOUT / "B3_prediction.json"
        if pj.exists():
            p = load_json(pj); A("\n### B3 pre-registered prediction (written " + str(p.get("written_at", "?")) + ", before test evaluation)\n")
            A("```json\n" + json.dumps(p["prediction"], indent=1) + "\n```\n")
            try:
                f = agg[(agg.regime == "far")]; g = lambda k, K: float(f[(f.kind == k) & (f.K == K)].query_acc_mean.iloc[0])
                A(f"Observed far-regime query accuracy: K=4 window={g('window',4):.3f}, b3={g('b3',4):.3f}, dense={g('dense',4):.3f}; "
                  f"K=16 window={g('window',16):.3f}, b3={g('b3',16):.3f}, dense={g('dense',16):.3f}. "
                  f"Falsifier (b3 within 5 points of window at K=4 far): **{'TRIGGERED' if abs(g('b3',4) - g('window',4)) < 0.05 else 'not triggered'}**.\n")
            except Exception as ex: A(f"(could not auto-evaluate prediction: {ex})\n")
    sw = _read(BOUT / "sweep.csv")
    if sw is not None:
        A("\nForward-only sweep (batch 1; untrained timing; learned weights irrelevant to cost). Median ms:\n")
        A(md(sw.pivot_table(index="T", columns="kind", values="median_ms").round(2).reset_index()))
        A("\nAttention state/cache bytes (fp16 equivalents, analytic):\n"); A(md(sw.pivot_table(index="T", columns="kind", values="state_bytes_fp16").reset_index()))
    # ---- C
    A("\n## Part C - pretrained KV memory (Qwen2.5-1.5B-Instruct, fp16, greedy)\n")
    c = _read(OUT / "partC" / "accuracy.csv")
    if c is not None:
        A("Exact-match accuracy with 95% paired-bootstrap CI and byte accounting (budget = packed INT4 token-wise bytes):\n"); A(md(c.round(4)))
        pdiff = _read(OUT / "partC" / "paired_differences.csv")
        if pdiff is not None: A("\nPaired differences (A minus B):\n"); A(md(pdiff.round(4)))
        for key in ("target_tokens", "position", "distractors"):
            t = _read(OUT / "partC" / f"accuracy_by_{key}.csv")
            if t is not None: A(f"\nAccuracy by {key}:\n"); A(md(t.round(3)))
        t = _read(OUT / "partC" / "accuracy_by_evidence_retention.csv")
        if t is not None: A("\nAccuracy vs share of evidence tokens kept at FP16:\n"); A(md(t.round(3)))
    pk = _read(OUT / "partC" / "bench_pack.csv")
    if pk is not None:
        A("\nPacked encode/decode benchmark (per K or V tensor of one layer; full-cache estimate = x 2 x 28 layers):\n")
        A(md(pk[["batch", "n_tokens", "scheme", "enc_ms_per_tensor", "dec_ms_per_tensor", "enc_ms_full_cache_est", "dec_ms_full_cache_est", "ratio"]].round(3)))
    A("\n## Figures\n" + "".join(f"![{n}]({n})\n" for n in ("B_accuracy.png", "B_sweep.png", "C_accuracy.png", "A_benchmark.png") if (RDIR / n).exists()))
    figures(st)
    A("\n## Method notes / limitations (read before interpreting)\n")
    A(open(__file__.replace("analysis.py", "NOTES.md")).read() if __import__("os").path.exists(__file__.replace("analysis.py", "NOTES.md")) else "")
    (OUT / "REPORT.md").write_text("\n".join(L)); return OUT / "REPORT.md"
