"""Latency / peak-memory benchmarking and sparsity counting.

All latency numbers are for DENSE FP16 execution of whatever weights are currently in the model (zeros and
fake-quantised weights still use dense matmuls).  They are *measured*; storage columns elsewhere are *computed*.
Timing protocol: warm-up repetitions, torch.cuda.synchronize() before and after each timed region,
fixed input shapes across methods, batch size 1, SDPA attention, greedy decoding, KV cache (DynamicCache).
Units: milliseconds.  Prefill (512 / 2048 tokens), decode (64 new tokens after a 512-token prompt) are timed separately;
the prompt prefill for the decode test is NOT included in the decode time.
"""
from __future__ import annotations

import statistics
import time

import torch

from . import config as C
from .modeling import eligible_names


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(xs):
    return {"mean_ms": statistics.fmean(xs), "std_ms": statistics.pstdev(xs), "median_ms": statistics.median(xs),
            "min_ms": min(xs), "reps": len(xs), "all_ms": xs}


@torch.inference_mode()
def benchmark(model, calib_ids, reps=C.TIMING_REPS, warmup=C.TIMING_WARMUP):
    dev = next(model.parameters()).device
    flat = [t for seq in calib_ids[:4] for t in seq]            # 2048 fixed tokens
    out = {"unit": "milliseconds", "reps": reps, "warmup": warmup, "batch_size": 1,
           "note": "dense FP16 execution; zeros/fake-quantised weights are not accelerated"}
    torch.cuda.empty_cache()
    out["resident_weight_bytes"] = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for L in C.PREFILL_LENGTHS:
        ids = torch.tensor([flat[:L]], device=dev)
        ts = []
        for r in range(warmup + reps):
            _sync()
            t0 = time.perf_counter()
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            _sync()
            if r >= warmup:
                ts.append((time.perf_counter() - t0) * 1e3)
        out[f"prefill_{L}"] = _stats(ts)
    # decode
    ids = torch.tensor([flat[:C.DECODE_PROMPT]], device=dev)
    ts = []
    for r in range(warmup + reps):
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        past, nxt = o.past_key_values, o.logits[:, -1].argmax(-1, keepdim=True)
        _sync()
        t0 = time.perf_counter()
        for _ in range(C.DECODE_TOKENS):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        _sync()
        if r >= warmup:
            ts.append((time.perf_counter() - t0) * 1e3)
    d = _stats(ts)
    d["per_token_mean_ms"] = d["mean_ms"] / C.DECODE_TOKENS
    out[f"decode_{C.DECODE_TOKENS}tok_after_{C.DECODE_PROMPT}"] = d
    out["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return out


@torch.no_grad()
def sparsity_counts(model):
    """Effective non-zeros over ALL eligible weights (excluded parameters are never counted)."""
    tot = nnz = 0
    per = {}
    for i, name, m in eligible_names(model):
        w = m.weight
        n = w.numel()
        z = int((w == 0).sum().item())
        tot += n
        nnz += n - z
        per[f"L{i:02d}.{name}"] = {"n": n, "zeros": z}
    return {"eligible_weights": tot, "nonzeros": nnz, "zeros": tot - nnz, "nonzero_fraction": nnz / tot,
            "achieved_sparsity": (tot - nnz) / tot, "per_projection": per}
