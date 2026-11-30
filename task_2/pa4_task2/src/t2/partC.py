"""Part C driver: 180 frozen retrieval prompts x 6 methods on Qwen2.5-1.5B-Instruct; bootstrap; pack/unpack benchmark."""
from __future__ import annotations
import gzip, json, time
import numpy as np, pandas as pd, torch
from . import kvq
from .config import DATA_REPO, OUT, QWEN, Settings
from .kvcache import METHODS, eos_ids_for, run_prompt
from .utils import device, env_record, paired_bootstrap, save_json, now, sync, mem_reset, mem_peak

COUT = OUT / "partC"


def load_cases(limit=0):
    rows = [json.loads(l) for l in gzip.open(DATA_REPO / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz", "rt")]
    if limit:                                                   # quick mode: spread over the grid
        step = max(1, len(rows) // limit); rows = rows[::step][:limit]
    return rows


def load_model(name=QWEN):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device()).eval()
    return model, tok


def run_eval(st: Settings, model=None, tok=None, methods=METHODS):
    COUT.mkdir(parents=True, exist_ok=True); f = COUT / "results.jsonl"
    done = set()
    if f.exists():
        for l in f.read_text().splitlines():
            r = json.loads(l); done.add((r["id"], r["method"]))
    cases = load_cases(st.C_limit)
    todo = [c for c in cases if any((c["id"], m) not in done for m in methods)]
    if not todo: print("[C] eval complete (cached)"); return
    if model is None: model, tok = load_model()
    eos = eos_ids_for(tok); t0 = time.time()
    save_json(COUT / "env.json", env_record({"model": QWEN, "settings": st.__dict__, "methods": list(methods)}))
    with open(f, "a") as fh:
        for i, c in enumerate(todo):
            want = [m for m in methods if (c["id"], m) not in done]
            for r in run_prompt(model, tok, c, want, st, eos):
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 5 == 0: print(f"[C] {i + 1}/{len(todo)} {c['id']} t={time.time() - t0:.0f}s", flush=True)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None


def analyse(st: Settings):
    df = pd.DataFrame([json.loads(l) for l in (COUT / "results.jsonl").read_text().splitlines()])
    ids = sorted(df.id.unique()); piv = df.pivot(index="id", columns="method", values="correct").loc[ids]
    meth = [m for m in METHODS if m in piv.columns]
    rows = []
    for m in meth:
        s = paired_bootstrap([piv[m].values.astype(float)], lambda a: a.mean(), st.n_boot, 6304)
        b = df[df.method == m]
        rows.append({"method": m, "n": len(piv), "accuracy": s["estimate"], "ci_lo": s["lo"], "ci_hi": s["hi"],
                     "mean_kv_bytes": b.kv_bytes.mean(), "bytes_vs_fp16": (b.kv_bytes / b.kv_bytes_fp16).mean(),
                     "bytes_vs_budget": (b.kv_bytes / b.budget_bytes).mean(), "mean_fp16_evidence_retention": b.evidence_fp16_retention.mean()})
    acc = pd.DataFrame(rows); acc.to_csv(COUT / "accuracy.csv", index=False)
    pairs = [(m, "full_fp16") for m in meth if m != "full_fp16"] + \
        [("evict_question_aware", "evict_sink_recent"), ("int4_k_channel", "int4_token"), ("hybrid_fp16_int2", "int4_token"),
         ("hybrid_fp16_int2", "evict_question_aware"), ("hybrid_fp16_int2", "int4_k_channel")]
    pr = []
    for a, b in pairs:
        if a in piv and b in piv:
            s = paired_bootstrap([piv[a].values.astype(float), piv[b].values.astype(float)], lambda x, y: (x - y).mean(), st.n_boot, 6305)
            pr.append({"A": a, "B": b, "mean_diff_A_minus_B": s["estimate"], "ci_lo": s["lo"], "ci_hi": s["hi"],
                       "ci_excludes_0": bool(s["lo"] > 0 or s["hi"] < 0), "n": len(piv)})
    pd.DataFrame(pr).to_csv(COUT / "paired_differences.csv", index=False)
    for key in ("target_tokens", "position", "distractors"):
        df.groupby(["method", key]).correct.mean().unstack(0).to_csv(COUT / f"accuracy_by_{key}.csv")
    ev = df[df.method.isin(["evict_sink_recent", "evict_question_aware", "hybrid_fp16_int2"])]
    ev.groupby(["method", ev.evidence_fp16_retention.round(1)]).correct.agg(["mean", "count"]).to_csv(COUT / "accuracy_by_evidence_retention.csv")
    return acc, pd.DataFrame(pr)


# ---------------------------------------------------------------- packed encode/decode benchmark
def bench_pack(st: Settings, kvh=2, dh=128, nlayers=28):
    dev = device(); cuda = dev.type == "cuda"; rows = []
    def timeit(fn):
        for _ in range(2): fn()
        ts = []
        for _ in range(st.C_bench_reps):
            sync(); t = time.perf_counter(); fn(); sync(); ts.append(1e3 * (time.perf_counter() - t))
        ts.sort(); return ts[len(ts) // 2], ts[0], ts[-1]
    for B in st.C_bench_batches:
        for n in st.C_lengths:
            x = torch.randn(B, kvh, n, dh, device=dev, dtype=torch.float16)
            for name, dim, bits in (("int4_token", -1, 4), ("int4_k_channel", 2, 4), ("int2_token", -1, 2)):
                def enc():
                    c, s, z, m = kvq.quantize(x, dim, 64, bits); return kvq.pack(c, bits), s, z, m
                def dec(): kvq.dequantize(kvq.unpack(p, bits), s, z, m)
                p, s, z, m = enc()
                te = timeit(enc); td = timeit(dec)
                real = p.numel() + s.numel() * 2 + z.numel() * 2
                assert abs(real - kvq.packed_bytes(x.numel(), bits)) < 1
                rows.append({"batch": B, "n_tokens": n, "scheme": name, "enc_ms_per_tensor": te[0], "enc_min": te[1], "enc_max": te[2],
                             "dec_ms_per_tensor": td[0], "dec_min": td[1], "dec_max": td[2],
                             "enc_ms_full_cache_est": te[0] * 2 * nlayers, "dec_ms_full_cache_est": td[0] * 2 * nlayers,
                             "packed_bytes_per_tensor": real, "fp16_bytes_per_tensor": x.numel() * 2, "ratio": real / (x.numel() * 2),
                             "enc_GBps_fp16_in": x.numel() * 2 / 1e9 / (te[0] / 1e3), "dec_GBps_fp16_out": x.numel() * 2 / 1e9 / (td[0] / 1e3)})
                print(f"[C] bench B={B} n={n} {name} enc={te[0]:.3f}ms dec={td[0]:.3f}ms", flush=True)
            def cp(): x.clone()
            tc = timeit(cp)
            rows.append({"batch": B, "n_tokens": n, "scheme": "fp16_copy(reference)", "enc_ms_per_tensor": tc[0], "dec_ms_per_tensor": tc[0],
                         "packed_bytes_per_tensor": x.numel() * 2, "fp16_bytes_per_tensor": x.numel() * 2, "ratio": 1.0})
            del x; mem_reset()
    df = pd.DataFrame(rows); COUT.mkdir(parents=True, exist_ok=True); df.to_csv(COUT / "bench_pack.csv", index=False); return df


def run_all(st: Settings):
    run_eval(st); analyse(st); bench_pack(st)
