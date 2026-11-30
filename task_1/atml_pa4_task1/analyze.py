#!/usr/bin/env python
"""Aggregate results: summary tables, paired bootstrap CIs, resource accounting, figures, qualitative cases.

  python analyze.py --data-root /path/to/atml-pa4-datasets-main --out results

Needs only numpy + matplotlib (no GPU / torch): everything is read from <out>/conditions, <out>/raw, <out>/sensitivity.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from pa4 import allocation as AL
from pa4 import config as C
from pa4 import stats as BS
from pa4.data import Data, hs_build

SHAPES = ([(1536, 1536), (256, 1536), (256, 1536), (1536, 1536), (8960, 1536), (8960, 1536), (1536, 8960)] * 28)
ORDER = (["baseline"] + [f"P1_s{s}" for s in (25, 50, 75)] + [f"P2_s{s}" for s in (25, 50, 75)] +
         ["P3_s50", "P3_s75", "S24_wanda_2to4"] + [f"Q1_b{b}" for b in (8, 4, 3)] +
         [f"Q2_b{b}" for b in (8, 4, 3)] + ["Q3_b4", "Q3_b3"])


def load(out):
    conds, raws = {}, {}
    for n in ORDER:
        p = out / "conditions" / f"{n}.json"
        if p.exists():
            conds[n] = json.loads(p.read_text())
            raws[n] = dict(np.load(out / "raw" / f"{n}.npz"))
    return conds, raws


def fmt_ci(ci, nd=3):
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=C.BOOTSTRAP_B)
    args = ap.parse_args()
    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    conds, raws = load(out)
    assert "baseline" in conds, "run the baseline stage first"
    data = Data(args.data_root)
    hs_items = [hs_build(r["example"]) for r in data.hs]
    gold = np.array([g for _, _, g in hs_items])
    char_len = np.array([[float(len(c)) for c in ch] for _, ch, _ in hs_items])
    base_raw = raws["baseline"]
    report = []

    # ------------------------------------------------------------------ 1. quality summary ----
    rows, csv_rows, paired_vs_base = [], [], {}
    for n, c in conds.items():
        m, r = c["metrics"], raws[n]
        row = {"condition": n}
        for suite, nk, ck in [("wikitext2", "wiki_nll", "wiki_cnt"), ("c4_val", "c4_nll", "c4_cnt")]:
            pp = BS.paired_ppl(base_raw[nk], base_raw[ck], r[nk], r[ck], args.B)
            row[suite] = pp
        h = BS.paired_hs(base_raw["hs_ll"], r["hs_ll"], gold, char_len, args.B)
        row["hs"] = h
        paired_vs_base[n] = row
        rows.append([n,
                     f"{m['wikitext2']['ppl']:.3f}", f"{row['wikitext2']['delta_ppl']:+.3f} {fmt_ci(row['wikitext2']['delta_ppl_ci95'], 2)}",
                     f"{m['c4_val']['ppl']:.3f}", f"{row['c4_val']['delta_ppl']:+.3f} {fmt_ci(row['c4_val']['delta_ppl_ci95'], 2)}",
                     f"{m['wikitext2']['mean_nll']:.4f}/{m['c4_val']['mean_nll']:.4f}",
                     f"{m['wikitext2']['N']}/{m['c4_val']['N']}",
                     f"{h['acc']['b']:.4f} ({h['n']})", f"{h['acc']['delta']:+.4f} {fmt_ci(h['acc']['ci95'], 3)}",
                     f"{h['acc_norm']['b']:.4f}", f"{h['acc_norm']['delta']:+.4f} {fmt_ci(h['acc_norm']['ci95'], 3)}"])
        csv_rows.append(",".join(map(str, [n, m['wikitext2']['ppl'], m['c4_val']['ppl'], h['acc']['b'], h['acc_norm']['b'], h['n']])))
    report.append(f"## 1. Quality (paired changes vs the unchanged FP16 model; 95% bootstrap CIs, B={args.B})\n")
    report.append(md_table(["condition", "wiki PPL", "ΔPPL [95% CI]", "C4 PPL", "ΔPPL [95% CI]", "mean NLL wiki/C4", "N scored",
                            "HS acc (n)", "Δacc [CI]", "HS acc_norm", "Δacc_norm [CI]"], rows))
    (out / "summary_quality.csv").write_text("condition,wiki_ppl,c4_ppl,hs_acc,hs_acc_norm,hs_n\n" + "\n".join(csv_rows) + "\n")
    (out / "paired_vs_baseline.json").write_text(json.dumps(paired_vs_base, indent=1))

    # ------------------------------------------------------------------ 2. adaptive vs fixed ----
    pairs = [("P3_s50", "P2_s50"), ("P3_s75", "P2_s75"), ("Q3_b4", "Q2_b4"), ("Q3_b3", "Q2_b3"),
         ("S24_wanda_2to4", "P2_s50")]   # structured 2:4 minus unstructured 50% (same Wanda score, same sparsity)
    pr, pj = [], {}
    for b, a in pairs:
        if a in conds and b in conds:
            d = {}
            for suite, nk, ck in [("wikitext2", "wiki_nll", "wiki_cnt"), ("c4_val", "c4_nll", "c4_cnt")]:
                d[suite] = BS.paired_ppl(raws[a][nk], raws[a][ck], raws[b][nk], raws[b][ck], args.B)
            d["hs"] = BS.paired_hs(raws[a]["hs_ll"], raws[b]["hs_ll"], gold, char_len, args.B)
            d["calib_nll_delta"] = conds[b]["metrics"]["calibration_nll_128x512"] - conds[a]["metrics"]["calibration_nll_128x512"]
            d["dev_nll_delta"] = conds[b]["metrics"]["development_nll_32x512"] - conds[a]["metrics"]["development_nll_32x512"]
            pj[f"{b}-{a}"] = d
            pr.append([f"{b} − {a}",
                       f"{d['wikitext2']['delta_ppl']:+.3f} {fmt_ci(d['wikitext2']['delta_ppl_ci95'], 2)}",
                       f"{d['c4_val']['delta_ppl']:+.3f} {fmt_ci(d['c4_val']['delta_ppl_ci95'], 2)}",
                       f"{d['hs']['acc']['delta']:+.4f} {fmt_ci(d['hs']['acc']['ci95'], 3)} (n={d['hs']['n']})",
                       f"{d['hs']['acc_norm']['delta']:+.4f} {fmt_ci(d['hs']['acc_norm']['ci95'], 3)}",
                       f"{d['calib_nll_delta']:+.4f} / {d['dev_nll_delta']:+.4f}"])
    (out / "paired_adaptive_vs_fixed.json").write_text(json.dumps(pj, indent=1))
    report.append("\n## 2. Paired comparisons at matched budget (second − first; negative ΔPPL = second is better)\n")
    report.append(md_table(["comparison", "ΔPPL wiki [CI]", "ΔPPL C4 [CI]", "Δ HS acc [CI]", "Δ HS acc_norm [CI]",
                            "Δ calibration NLL / Δ dev NLL"], pr))
    if "S24_wanda_2to4" in conds and "P2_s50" in conds:
        a, b = conds["P2_s50"], conds["S24_wanda_2to4"]
        report.append("\n**2:4 vs unstructured 50% (identical eligible-weight sparsity, Wanda ranking; quality/representation only, no sparse-tensor-core claim):** "
                      f"mean local layer-output error {b['info']['local_error_mean']:.4g} (2:4) vs {a['info']['local_error_mean']:.4g} (unstructured); "
                      f"achieved sparsity {b['achieved']['achieved_sparsity']:.4f} vs {a['achieved']['achieved_sparsity']:.4f}; "
                      f"sparse-format bytes {b['storage']['sparse_total_bytes']:,} vs {a['storage']['sparse_total_bytes']:,} "
                      "(both 36 bits per 4 weights: 2:4 = 2x16 value bits + 2x2 index bits; mask model = 4 mask bits + 2x16). "
                      "HellaSwag for this pair uses the 512-example diagnostic subset.\n")
    report.append("PPL intervals resample whole fixed evaluation windows and recompute pooled NLL before exponentiating; "
                   "HellaSwag intervals resample examples (P3_s75 vs P2_s75 uses the 512-example diagnostic subset only).\n")

    # ------------------------------------------------------------------ 3. matched budgets ----
    mb = []
    for s in (50, 75):
        names = [f"P1_s{s}", f"P2_s{s}", f"P3_s{s}"]
        if all(x in conds for x in names):
            zs = [conds[x]["achieved"]["zeros"] for x in names]
            nat = conds["baseline"]["achieved"]["zeros"]
            mb.append([f"zeros @ {s}% (target {AL.zero_budget(SHAPES, s / 100):,}; natural zeros {nat})"] + [f"{z:,}" for z in zs]
                      + ["match" if max(zs) - min(zs) <= nat else "MISMATCH"])
    for b in (4, 3):
        if f"Q2_b{b}" in conds and f"Q3_b{b}" in conds:
            q2, q3 = conds[f"Q2_b{b}"]["storage"]["packed_total_bytes"], conds[f"Q3_b{b}"]["storage"]["packed_total_bytes"]
            mb.append([f"packed total bytes INT{b} budget", f"Q2: {q2:,}", f"Q3: {q3:,}", f"slack {q2 - q3:,}",
                       "OK" if q3 <= q2 else "VIOLATION"])
    report.append("\n## 3. Matched-budget checks\n")
    report.append(md_table(["budget", "A", "B", "C", "status"], [r + [""] * (5 - len(r)) for r in mb]))

    # ------------------------------------------------------------------ 4. resources ----------
    rrows = []
    base_b = conds["baseline"]["benchmark"]
    meta = {}
    for fn in ["calib/collect_meta.json"]:
        p = out / fn
        if p.exists():
            meta["collect_s"] = json.loads(p.read_text())["seconds"]
    for fn, k in [("sensitivity/prune_probe.json", "prune_probe_s"), ("sensitivity/quant_probe.json", "quant_probe_s")]:
        p = out / fn
        if p.exists():
            meta[k] = json.loads(p.read_text())["seconds"]
    for n, c in conds.items():
        st, b, a = c["storage"], c["benchmark"], c["achieved"]
        size = st.get("packed_total_bytes") or st.get("sparse_total_bytes") or st.get("total_bytes")
        rrows.append([n, f"{a['nonzero_fraction']:.4f}", f"{a['nonzeros']:,}",
                      f"{st['dense_fp16_bytes'] / 1e6:.1f}", f"{size / 1e6:.1f}",
                      f"{st['dense_fp16_bytes'] / size:.2f}×",
                      f"{st.get('nominal_bits_per_eligible_weight', float('nan')):.3f}" if "nominal_bits_per_eligible_weight" in st else "–",
                      f"{c['apply_seconds']:.1f}", f"{b['peak_allocated_bytes'] / 2**20:.0f}",
                      f"{b['prefill_512']['mean_ms']:.1f}±{b['prefill_512']['std_ms']:.1f}",
                      f"{b['prefill_2048']['mean_ms']:.1f}±{b['prefill_2048']['std_ms']:.1f}",
                      f"{b['decode_64tok_after_512']['per_token_mean_ms']:.2f}",
                      f"{base_b['prefill_2048']['mean_ms'] / b['prefill_2048']['mean_ms']:.2f}×"])
    report.append("\n## 4. Resource accounting\n")
    report.append("Size = computed packed/sparse serialized bytes (MB, all metadata + FP16 non-eligible params, tied counted once); "
                  f"latency/peak memory = MEASURED dense-FP16 execution (ms, {C.TIMING_REPS} warmed-up reps, batch 1, sync'd); "
                  "last column = measured prefill-2048 speed-up vs baseline (≈1× expected: no sparse/low-bit kernels).\n")
    report.append(md_table(["condition", "nz frac", "nonzeros", "dense FP16 MB", "packed/sparse MB", "theor. compression",
                            "nominal bits/elig. weight", "compress s", "peak alloc MiB", "prefill512 ms", "prefill2048 ms",
                            "decode ms/tok", "measured speed-up"], rrows))
    report.append(f"Shared one-off costs: {json.dumps(meta)} (seconds).\n")

    # ------------------------------------------------------------------ 5. figures ------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def have(*ns):
        return all(n in conds for n in ns)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, suite, nm in zip(axes, ["wikitext2", "c4_val"], ["WikiText-2", "C4 val"]):
        for meth, col in [("P1", "C0"), ("P2", "C1"), ("P3", "C2")]:
            xs, ys = [], []
            for s in (25, 50, 75):
                n = f"{meth}_s{s}"
                if n in conds:
                    xs.append(s / 100); ys.append(conds[n]["metrics"][suite]["ppl"])
            if xs:
                ax.plot(xs, ys, "o-", color=col, label={"P1": "P1 magnitude", "P2": "P2 Wanda", "P3": "P3 nonuniform Wanda"}[meth])
        ax.axhline(conds["baseline"]["metrics"][suite]["ppl"], color="k", ls="--", lw=1, label="FP16 baseline")
        ax.set_yscale("log"); ax.set_xlabel("global eligible-weight sparsity"); ax.set_ylabel("perplexity"); ax.set_title(nm)
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / "pruning_quality_vs_sparsity.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, suite, nm in zip(axes, ["wikitext2", "c4_val"], ["WikiText-2", "C4 val"]):
        for meth, col in [("Q1", "C0"), ("Q2", "C1"), ("Q3", "C2")]:
            pts = [(conds[n]["storage"]["packed_total_bytes"] / 1e6, conds[n]["metrics"][suite]["ppl"], n)
                   for n in ORDER if n.startswith(meth) and n in conds]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, label=meth)
                for x, y, n in pts:
                    ax.annotate(n.split("_")[1], (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.axhline(conds["baseline"]["metrics"][suite]["ppl"], color="k", ls="--", lw=1, label="FP16")
        ax.set_yscale("log"); ax.set_xlabel("total packed model bytes (MB, incl. scales/zeros)"); ax.set_ylabel("perplexity"); ax.set_title(nm)
        ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / "quant_quality_vs_bytes.png", dpi=160); plt.close(fig)

    def heat(ax, d, title, uids, fmt=None, log=False, cmap="viridis"):
        M = np.array([[d[f"L{i:02d}.{p}"] for p in C.PROJ_NAMES] for i in range(28)], dtype=float)
        if log:
            M = np.log10(np.maximum(M, 1e-8))
        im = ax.imshow(M, aspect="auto", cmap=cmap)
        ax.set_xticks(range(7)); ax.set_xticklabels([p.replace("_proj", "") for p in C.PROJ_NAMES], rotation=45)
        ax.set_ylabel("block"); ax.set_title(title, fontsize=9)
        plt.colorbar(im, ax=ax)

    sens_dir = out / "sensitivity"
    if (sens_dir / "prune_probe.json").exists():
        P = json.loads((sens_dir / "prune_probe.json").read_text())
        panels = [(P["delta"]["0.5"], "P3 sensitivity: isolated ΔNLL, Wanda 50% (log10 nats)", True),
                  (P["delta"]["0.75"], "isolated ΔNLL, Wanda 75% (log10 nats)", True),
                  (P["local"]["0.5"], "local rel. output error, 50% (log10)", True),
                  (P["owl"], "OWL outlier ratio (M=5)", False)]
        for s in (50, 75):
            if f"P3_s{s}" in conds:
                panels.append((conds[f"P3_s{s}"]["info"]["sparsity_map"], f"P3 final sparsity map (global {s}%)", False))
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 7))
        for ax, (d, t, lg) in zip(np.atleast_1d(axes), panels):
            heat(ax, d, t, None, log=lg)
        fig.tight_layout(); fig.savefig(fig_dir / "p3_sensitivity_and_sparsity_maps.png", dpi=150); plt.close(fig)
    if (sens_dir / "quant_probe.json").exists():
        Q = json.loads((sens_dir / "quant_probe.json").read_text())
        panels = [(Q["delta"]["2"], "Q3 sensitivity: isolated ΔNLL, 2-bit AWQ (log10)", True),
                  (Q["delta"]["3"], "isolated ΔNLL, 3-bit (log10)", True),
                  (Q["delta"]["4"], "isolated ΔNLL, 4-bit (log10)", True),
                  (Q["local"]["3"], "local rel. output error, 3-bit (log10)", True)]
        for b in (4, 3):
            if f"Q3_b{b}" in conds:
                panels.append(({u: float(v) for u, v in conds[f"Q3_b{b}"]["info"]["bits"].items()}, f"Q3 bit map (≤ Q2 INT{b} bytes)", False))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 7))
        for ax, (d, t, lg) in zip(np.atleast_1d(axes), panels):
            heat(ax, d, t, None, log=lg, cmap="viridis" if lg else "magma")
        fig.tight_layout(); fig.savefig(fig_dir / "q3_sensitivity_and_bit_maps.png", dpi=150); plt.close(fig)

    # calibration criterion vs held-out
    names = [n for n in ORDER if n in conds and n != "baseline"]
    cal = np.array([conds[n]["metrics"]["calibration_nll_128x512"] for n in names])
    dev = np.array([conds[n]["metrics"]["development_nll_32x512"] for n in names])
    held = np.array([conds[n]["metrics"]["wikitext2"]["mean_nll"] for n in names])
    held2 = np.array([conds[n]["metrics"]["c4_val"]["mean_nll"] for n in names])
    loc = np.array([conds[n]["info"].get("local_error_mean", np.nan) for n in names])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, x, xl in zip(axes, [cal, dev, loc], ["calibration NLL (128×512 C4 train)", "development NLL (32×512 C4 train)", "mean local layer-output rel. error"]):
        ok = ~np.isnan(x)
        ax.scatter(x[ok], held2[ok], c="C1", label="C4 val NLL"); ax.scatter(x[ok], held[ok], c="C0", marker="s", label="WikiText-2 NLL")
        for xi, yi, n in zip(x[ok], held2[ok], np.array(names)[ok]):
            ax.annotate(n, (xi, yi), fontsize=6)
        ax.set_xlabel(xl); ax.set_ylabel("held-out mean NLL"); ax.grid(alpha=.3)
        if xl.startswith("mean local"):
            ax.set_xscale("log")
        ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "calibration_vs_heldout.png", dpi=150); plt.close(fig)
    ok = ~np.isnan(loc)
    report.append("\n## 5. Does the calibration criterion predict held-out quality?\n")
    report.append(f"Spearman rank correlation across all {len(names)} compressed conditions: calibration NLL vs C4-val NLL = "
                  f"{spearman(cal, held2):.3f}; vs WikiText-2 NLL = {spearman(cal, held):.3f}; development NLL vs C4-val = "
                  f"{spearman(dev, held2):.3f}; mean local output error vs C4-val NLL = {spearman(loc[ok], held2[ok]):.3f} (n={int(ok.sum())}).\n")
    rows = []
    for k, d in pj.items():
        rows.append([k, f"{d['calib_nll_delta']:+.4f}", f"{d['dev_nll_delta']:+.4f}",
                     f"{d['wikitext2']['delta_nll']:+.4f}", f"{d['c4_val']['delta_nll']:+.4f}",
                     "yes" if (d["calib_nll_delta"] < 0) == (d["c4_val"]["delta_nll"] < 0) else "NO"])
    report.append(md_table(["adaptive − fixed", "Δ calib NLL", "Δ dev NLL", "Δ wiki NLL", "Δ C4 NLL", "sign carries over (C4)?"], rows))
    for tag in ("p3", "q3"):
        p = out / "selection" / f"{tag}_selection.json"
        if p.exists():
            report.append(f"\nSelection effort ({tag.upper()}): every candidate and its development NLL is in `selection/{tag}_selection.json` "
                           "(unsuccessful designs are retained there).\n")

    # ------------------------------------------------------------------ 6. qualitative --------
    cfgs = [n for n in ["baseline", "P2_s50", "P3_s50", "Q2_b3", "Q3_b3"] if n in conds]
    ndiag = C.HELLASWAG_DIAG
    pred = {n: (raws[n]["hs_ll"][:ndiag].argmax(1)) for n in cfgs}
    sel, why = [], {}
    for i in range(4):
        sel.append(i); why[i] = "first manifest IDs"
    def pick(cond, tag, k=3):
        got = [i for i in range(ndiag) if i not in sel and cond(i)][:k]
        for i in got:
            sel.append(i); why[i] = tag
    if "P3_s50" in pred and "P2_s50" in pred:
        pick(lambda i: pred["baseline"][i] == gold[i] and pred["P2_s50"][i] != gold[i] and pred["P3_s50"][i] == gold[i], "P3 repairs a P2 failure")
        pick(lambda i: pred["baseline"][i] == gold[i] and pred["P2_s50"][i] == gold[i] and pred["P3_s50"][i] != gold[i], "P3 breaks a case P2 gets right")
    if "Q3_b3" in pred and "Q2_b3" in pred:
        pick(lambda i: pred["baseline"][i] == gold[i] and pred["Q2_b3"][i] != gold[i] and pred["Q3_b3"][i] == gold[i], "Q3 repairs a Q2 failure")
        pick(lambda i: pred["baseline"][i] == gold[i] and pred["Q2_b3"][i] == gold[i] and pred["Q3_b3"][i] != gold[i], "Q3 breaks a case Q2 gets right")
    pick(lambda i: pred["baseline"][i] == gold[i] and all(pred[n][i] != gold[i] for n in cfgs if n != "baseline"), "all compressed configs fail", 2)
    q = ["\n## 6. Qualitative cases (same input, same candidates, per-configuration conditional log-likelihoods)\n",
         "Selection rule (fixed, deterministic, from the first-512 diagnostic subset): first 4 IDs, then the first ≤3 examples of each flip category in manifest order.\n"]
    for i in sel:
        query, choices, g = hs_items[i]
        q.append(f"\n**Example order={data.hs[i]['order']}** ({why[i]}) — context: _{query[:300]}_  gold = {g}\n")
        rows = []
        for n in cfgs:
            ll = raws[n]["hs_ll"][i]
            rows.append([n] + [f"{v:.2f}" for v in ll] + [int(ll.argmax()), int((ll / char_len[i]).argmax())])
        q.append(md_table(["config", "ll(0)", "ll(1)", "ll(2)", "ll(3)", "pred acc", "pred acc_norm"], rows))
        q.append("Endings: " + " | ".join(f"({k}) {c[:90]}" for k, c in enumerate(choices)) + "\n")
    q.append("\n### Greedy continuations of the same fixed prompts\n")
    for pi in range(len(conds["baseline"]["continuations"])):
        q.append(f"\n**Prompt {pi}**\n")
        for n in cfgs:
            q.append(f"- `{n}`: {conds[n]['continuations'][pi]!r}")
    report.extend(q)

    (out / "REPORT_TABLES.md").write_text("\n".join(report))
    print(f"wrote {out/'REPORT_TABLES.md'} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
