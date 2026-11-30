"""Part B: train/eval MQAR models (3 seeds), B3 prediction file, forward-only length sweep."""
from __future__ import annotations
import math, time, json
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from .config import OUT, Settings
from .mqar_data import COMBOS, REGIMES, build_train, load_eval
from .mqar_model import MQARNet, inference_state_floats, n_params
from .utils import device, load_json, mem_peak, mem_reset, now, save_json, env_record

BOUT = OUT / "partB"
KINDS = ("dense", "window", "linear", "sparse", "b3")

B3_PREDICTION = {
    "intervention": "b3 = hybrid layers: 2 sliding-window (W=64) heads + 2 gated delta-rule heads (state dh x dh per head, "
                    "independent of length).  Compared with window-only (same local heads) and dense.",
    "prediction": {
        "near": "b3 ~ window ~ dense (all queries within 63 tokens: the local heads suffice).",
        "far": "window collapses to roughly chance (1/64) since 2-layer reach is 126 < 128; b3 > window clearly via the "
               "delta-rule state, but b3 < dense, degrading as K grows (state capacity dh=32 per head per layer).",
        "ordering_expected_far_K16": "dense > b3 > window ~ sparse-or-linear",
        "falsifier": "If b3 far accuracy is within 5 points of window at K=4, the recurrent heads are not storing key-value pairs.",
    },
}


def lr_at(step, st):
    if step < st.warmup: return st.peak_lr * (step + 1) / st.warmup
    p = (step - st.warmup) / max(1, st.updates - st.warmup)
    return st.peak_lr * (st.final_lr_frac + (1 - st.final_lr_frac) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(net, data, bs=128):
    net.eval(); dev = device(); tok, lab, dist = data["tokens"], data["labels"], data["dist"]
    correct = np.zeros(lab.shape, bool)
    for i in range(0, len(tok), bs):
        t = torch.from_numpy(tok[i:i + bs]).to(dev)
        correct[i:i + bs] = (net(t).argmax(-1).cpu().numpy() == lab[i:i + bs])
    net.train(); return correct


def summarise(correct, data):
    """per (K,regime): query acc, sequence-exact acc, and per-distance-bucket query acc."""
    rows = []; lab, dist, K, reg = data["labels"], data["dist"], data["K"], data["regime"]
    for k, r in COMBOS:
        sel = (K == k) & (reg == REGIMES.index(r))
        m = lab[sel] >= 0; c = correct[sel]
        row = {"K": k, "regime": r, "n_seq": int(sel.sum()), "query_acc": float(c[m].mean()),
               "seq_acc": float(np.mean([c[i][m[i]].all() for i in range(len(c))]))}
        d = dist[sel][m]; cc = c[m]
        for lo, hi in ((1, 32), (32, 64), (64, 128), (128, 192), (192, 251)):
            b = (d >= lo) & (d < hi); row[f"acc_d{lo}-{hi - 1}"] = float(cc[b].mean()) if b.any() else float("nan")
        rows.append(row)
    return rows


def train_one(kind, seed, st: Settings, train, dev_data, test_data, resume=True):
    tag = f"{kind}_s{seed}"; ck = BOUT / "runs"; ck.mkdir(parents=True, exist_ok=True)
    fin = ck / f"{tag}.json"
    if resume and fin.exists(): print(f"[B] {tag} cached"); return load_json(fin)
    dev = device(); torch.manual_seed(seed); np.random.seed(seed)
    net = MQARNet(kind, d=st.d_model, h=st.n_heads, layers=st.n_layers, window=st.window).to(dev)
    decay = [p for n, p in net.named_parameters() if p.ndim >= 2]; nod = [p for n, p in net.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": st.weight_decay}, {"params": nod, "weight_decay": 0.0}],
                            lr=st.peak_lr, betas=(0.9, 0.95))
    N = len(train["tokens"]); perm = np.random.RandomState(seed).permutation(N)
    # one pass over a seed-specific order of the fixed pool (updates*batch examples, no repeats when pool is big enough)
    hist = []; curve = []; t0 = time.time(); net.train()
    tok_all = torch.from_numpy(train["tokens"]); lab_all = torch.from_numpy(train["labels"].astype(np.int64))
    for step in range(st.updates):
        idx = torch.from_numpy(perm[(step * st.batch) % N:(step * st.batch) % N + st.batch])
        if len(idx) < st.batch: idx = torch.from_numpy(perm[:st.batch])
        t, y = tok_all[idx].to(dev), lab_all[idx].to(dev)
        for g in opt.param_groups: g["lr"] = lr_at(step, st)
        logits = net(t); loss = F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), st.clip); opt.step()
        if not torch.isfinite(loss): raise RuntimeError(f"{tag}: non-finite loss at step {step}")
        if step % 50 == 0: curve.append({"step": step, "loss": float(loss), "grad_norm": float(gn)})
        if (step + 1) in st.eval_at:                                  # development-set curve only (test untouched)
            c = evaluate(net, dev_data); s = summarise(c, dev_data)
            hist.append({"step": step + 1, "dev_mean_query_acc": float(np.mean([r["query_acc"] for r in s])),
                         "dev": s, "elapsed_s": time.time() - t0})
            print(f"[B] {tag} step {step + 1} dev_acc={hist[-1]['dev_mean_query_acc']:.3f} loss={float(loss):.3f} t={time.time() - t0:.0f}s", flush=True)
    c = evaluate(net, test_data)                                      # test evaluated once, after training
    test = summarise(c, test_data)
    # per-sequence correctness kept for paired bootstrap
    np.savez_compressed(ck / f"{tag}_testcorrect.npz", correct=c)
    out = {"kind": kind, "seed": seed, "params": n_params(net), "train_seconds": time.time() - t0, "curve": curve,
           "dev_history": hist, "test": test, "state_floats_L256": inference_state_floats(kind, st.d_model, st.n_heads, st.n_layers, st.window, 256)}
    save_json(fin, out); return out


def run_train(st: Settings, kinds=KINDS):
    BOUT.mkdir(parents=True, exist_ok=True)
    pred = BOUT / "B3_prediction.json"
    if not pred.exists():                                              # committed BEFORE any test evaluation
        save_json(pred, dict(B3_PREDICTION, written_at=now(), note="written before any B3 test-set evaluation"))
    train = build_train(st.updates * st.batch); dev_d = load_eval("dev", st.n_dev); test_d = load_eval("test", st.n_test)
    save_json(BOUT / "env.json", env_record({"settings": st.__dict__}))
    res = []
    for kind in kinds:
        for seed in st.seeds:
            res.append(train_one(kind, seed, st, train, dev_d, test_d))
    return res


# ---------------------------------------------------------------- forward-only sweep
def run_sweep(st: Settings, kinds=KINDS):
    dev = device(); cuda = dev.type == "cuda"; rows = []
    for kind in kinds:
        torch.manual_seed(0)
        net = MQARNet(kind, d=st.d_model, h=st.n_heads, layers=st.n_layers, window=st.window).to(dev).eval()
        for T in st.sweep_T:
            tok = torch.randint(2, 256, (1, T), device=dev)
            def fwd():
                with torch.no_grad(): return net(tok)
            try:
                fwd(); mem_reset(); ts = []
                for _ in range(st.sweep_reps):
                    if cuda:
                        torch.cuda.synchronize(); t = time.perf_counter(); fwd(); torch.cuda.synchronize()
                    else:
                        t = time.perf_counter(); fwd()
                    ts.append(1e3 * (time.perf_counter() - t))
                ts.sort(); pm = mem_peak()
                rows.append({"kind": kind, "T": T, "status": "ok", "median_ms": ts[len(ts) // 2], "min_ms": ts[0], "max_ms": ts[-1],
                             "peak_alloc_mb": pm["allocated_mb"], "state_floats": inference_state_floats(kind, st.d_model, st.n_heads, st.n_layers, st.window, T),
                             "state_bytes_fp16": 2 * inference_state_floats(kind, st.d_model, st.n_heads, st.n_layers, st.window, T)})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rows.append({"kind": kind, "T": T, "status": "OOM"})
            print(f"[B] sweep {kind} T={T} {rows[-1].get('median_ms')}", flush=True)
    df = pd.DataFrame(rows); BOUT.mkdir(parents=True, exist_ok=True); df.to_csv(BOUT / "sweep.csv", index=False); return df
