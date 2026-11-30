"""Part A: dense vs tiled online-softmax vs SDPA (A1-A3)."""
from __future__ import annotations
import math, time
import pandas as pd
import torch
from .attn_ops import dense_causal, detect_sdpa_backend, sdpa, tiled_causal
from .config import OUT, Settings
from .utils import device, mem_peak, mem_reset, now, save_json

AOUT = OUT / "partA"
DT = {"fp32": torch.float32, "fp16": torch.float16}


def make_qkv(B, H, L, d, seed, dev, dtype, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda: (torch.randn(B, H, L, d, generator=g) * scale).to(dev).to(dtype)
    return mk(), mk(), mk()


def methods(st):
    m = {"dense": lambda q, k, v: dense_causal(q, k, v)}
    for t in st.A_tiles:
        m[f"tiled{t}"] = (lambda t: lambda q, k, v: tiled_causal(q, k, v, t, t))(t)
    m["sdpa_auto"] = lambda q, k, v: sdpa(q, k, v)
    for b in ("flash", "efficient", "cudnn", "math"):
        m[f"sdpa_{b}"] = (lambda b: lambda q, k, v: sdpa(q, k, v, backend=b))(b)
    return m


def fwd_bwd(fn, q, k, v, G):
    q, k, v = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
    o = fn(q, k, v)
    (o.float() * G).sum().backward()
    return o.detach(), q.grad, k.grad, v.grad


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _try(fn):
    try:
        return fn(), None
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); return None, "OOM"
    except (RuntimeError, NotImplementedError) as e:
        return None, "unsupported: " + str(e).splitlines()[0][:90]


# ---------------------------------------------------------------- A1/A2/A3 correctness
def correctness(st: Settings) -> pd.DataFrame:
    dev = device(); rows = []
    ms = methods(st)
    for dn, dt in DT.items():
        if dev.type == "cpu" and dn == "fp16":
            continue                                           # CPU smoke test: fp16 attention not meaningful
        for L in st.A_lengths:
            q, k, v = make_qkv(st.A_B, st.A_H, L, st.A_d, 6304 + L, dev, dt)
            G = torch.randn(st.A_B, st.A_H, L, st.A_d, generator=torch.Generator().manual_seed(7)).to(dev)
            # reference: dense FP32 on the same (already rounded) inputs; beyond A_ref_max_len use exact tiled FP32
            ref_kind = "dense_fp32" if L <= st.A_ref_max_len else "tiled128_fp32 (dense infeasible)"
            ref_fn = ms["dense"] if L <= st.A_ref_max_len else ms.get("tiled128", ms[f"tiled{st.A_tiles[0]}"])
            qf, kf, vf = q.float(), k.float(), v.float()
            r, err = _try(lambda: fwd_bwd(ref_fn, qf, kf, vf, G))
            if r is None:
                rows.append({"dtype": dn, "L": L, "method": "REFERENCE", "status": err}); continue
            ro, rdq, rdk, rdv = r
            for name, fn in ms.items():
                if dn == "fp32" and name in ("sdpa_flash",):
                    rows.append({"dtype": dn, "L": L, "method": name, "status": "unsupported: flash needs fp16/bf16"}); continue
                res, err = _try(lambda: fwd_bwd(fn, q, k, v, G))
                if res is None:
                    rows.append({"dtype": dn, "L": L, "method": name, "status": err}); continue
                o, dq, dk, dv = res
                rows.append({"dtype": dn, "L": L, "method": name, "status": "ok", "reference": ref_kind,
                             "out_max_abs": float((o.float() - ro).abs().max()), "out_rel_l2": rel(o, ro),
                             "dQ_rel_l2": rel(dq, rdq), "dK_rel_l2": rel(dk, rdk), "dV_rel_l2": rel(dv, rdv),
                             "finite": bool(torch.isfinite(o).all() and torch.isfinite(dq).all())})
            del q, k, v, qf, kf, vf, ro, rdq, rdk, rdv; mem_reset()
        print(f"[A] correctness {dn} done", flush=True)
    df = pd.DataFrame(rows); AOUT.mkdir(parents=True, exist_ok=True); df.to_csv(AOUT / "correctness.csv", index=False)
    return df


def causality_and_edges(st: Settings) -> dict:
    dev = device(); res = {"causality": [], "edge_cases": []}
    ms = methods(st)
    L = min(512, max(st.A_lengths)); cut = L // 2
    for dn, dt in DT.items():
        if dev.type == "cpu" and dn == "fp16": continue
        q, k, v = make_qkv(2, 4, L, st.A_d, 11, dev, dt)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, cut:] = torch.randn_like(k2[:, :, cut:]) * 5; v2[:, :, cut:] = torch.randn_like(v2[:, :, cut:]) * 5
        for name in ("dense", f"tiled{st.A_tiles[0]}", "sdpa_auto", "sdpa_math"):
            o1, o2 = ms[name](q, k, v), ms[name](q, k2, v2)
            res["causality"].append({"dtype": dn, "method": name, "max_abs_change_in_past_outputs":
                                     float((o1[:, :, :cut].float() - o2[:, :, :cut].float()).abs().max())})
        # extreme scores: scale q,k so |score| is ~ s*s*d/sqrt(d)
        for sc in (1.0, 6.0, 20.0):
            q, k, v = make_qkv(2, 4, 256, st.A_d, 5, dev, dt, scale=sc)
            ref = dense_causal(q.float(), k.float(), v.float())
            for name in ("dense", f"tiled{st.A_tiles[0]}", "sdpa_auto"):
                o, err = _try(lambda: ms[name](q, k, v))
                res["edge_cases"].append({"case": f"extreme_scores(scale={sc})", "dtype": dn, "method": name,
                                          "finite": None if o is None else bool(torch.isfinite(o).all()),
                                          "rel_l2_vs_fp32_dense": None if o is None else rel(o, ref), "note": err})
        # all-masked rows: boolean mask that removes every key of queries 0..7 (and the sink column)
        q, k, v = make_qkv(2, 4, 128, st.A_d, 9, dev, dt)
        mask = torch.ones(128, 128, dtype=torch.bool, device=dev); mask[:8] = False
        ref = dense_causal(q.float(), k.float(), v.float(), mask)
        for name, fn in (("dense", lambda: dense_causal(q, k, v, mask)),
                         (f"tiled{st.A_tiles[0]}", lambda: tiled_causal(q, k, v, st.A_tiles[0], st.A_tiles[0], mask)),
                         ("sdpa_auto(bool attn_mask)", lambda: sdpa(q, k, v, mask=mask & _causal(128, dev)))):
            o, err = _try(fn)
            res["edge_cases"].append({"case": "all_masked_rows(0..7)", "dtype": dn, "method": name,
                                      "finite": None if o is None else bool(torch.isfinite(o).all()),
                                      "rel_l2_vs_fp32_dense": None if o is None else rel(torch.nan_to_num(o), ref), "note": err or
                                      ("masked rows are zeros" if o is not None and bool((o[:, :, :8] == 0).all()) else "masked rows NOT zeros (NaN/other)")})
    save_json(AOUT / "causality_edge_cases.json", res)
    return res


def _causal(L, dev):
    return torch.ones(L, L, dtype=torch.bool, device=dev).tril()


# ---------------------------------------------------------------- A2/A3 benchmarks
def _time(fn, reps, warm, cuda):
    for _ in range(warm): fn()
    ts = []
    for _ in range(reps):
        if cuda:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1))
        else:
            t = time.perf_counter(); fn(); ts.append(1e3 * (time.perf_counter() - t))
    ts = sorted(ts)
    return {"median_ms": ts[len(ts) // 2], "mean_ms": sum(ts) / len(ts), "min_ms": ts[0], "max_ms": ts[-1], "reps": reps}


def benchmark(st: Settings) -> pd.DataFrame:
    dev = device(); cuda = dev.type == "cuda"; rows = []
    ms = methods(st)
    for dn, dt in DT.items():
        if not cuda and dn == "fp16": continue
        for L in st.A_lengths:
            q, k, v = make_qkv(st.A_B, st.A_H, L, st.A_d, 6304 + L, dev, dt)
            G = torch.randn(st.A_B, st.A_H, L, st.A_d, generator=torch.Generator().manual_seed(7)).to(dev)
            backend = detect_sdpa_backend(q, k, v) if cuda else "cpu"
            for name, fn in ms.items():
                base = {"dtype": dn, "L": L, "method": name, "auto_sdpa_backend": backend if name == "sdpa_auto" else ""}
                if dn == "fp32" and name == "sdpa_flash":
                    rows.append(dict(base, status="unsupported: flash needs fp16/bf16")); continue
                # forward only
                def f_fwd():
                    with torch.no_grad(): return fn(q, k, v)
                mem_reset(); b0 = torch.cuda.memory_allocated() if cuda else 0
                t_f, err = _try(lambda: _time(f_fwd, st.A_reps, st.A_warmup, cuda))
                if t_f is None:
                    rows.append(dict(base, status=err, phase="forward")); mem_reset(); continue
                pm = mem_peak()
                rows.append(dict(base, status="ok", phase="forward", **t_f, peak_alloc_mb=pm["allocated_mb"],
                                 peak_extra_alloc_mb=pm["allocated_mb"] - b0 / 2**20, peak_reserved_mb=pm["reserved_mb"]))
                # forward + backward
                def f_fb(): fwd_bwd(fn, q, k, v, G)
                mem_reset(); b0 = torch.cuda.memory_allocated() if cuda else 0
                t_b, err = _try(lambda: _time(f_fb, st.A_reps, st.A_warmup, cuda))
                if t_b is None:
                    rows.append(dict(base, status=err, phase="forward+backward")); mem_reset(); continue
                pm = mem_peak()
                rows.append(dict(base, status="ok", phase="forward+backward", **t_b, peak_alloc_mb=pm["allocated_mb"],
                                 peak_extra_alloc_mb=pm["allocated_mb"] - b0 / 2**20, peak_reserved_mb=pm["reserved_mb"]))
            del q, k, v, G; mem_reset()
            print(f"[A] bench {dn} L={L} done", flush=True)
    df = pd.DataFrame(rows); AOUT.mkdir(parents=True, exist_ok=True); df.to_csv(AOUT / "benchmark.csv", index=False)
    return df


def run_all(st: Settings):
    from .utils import env_record
    AOUT.mkdir(parents=True, exist_ok=True)
    save_json(AOUT / "env.json", env_record({"A_shapes": dict(B=st.A_B, H=st.A_H, d=st.A_d, L=st.A_lengths)}))
    causality_and_edges(st); correctness(st); benchmark(st)
