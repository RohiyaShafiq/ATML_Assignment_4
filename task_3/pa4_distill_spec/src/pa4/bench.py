"""Steps 2 and 6: speculative-decoding benchmarks (original draft baseline, and distilled merged drafts).

Protocol
--------
* Target = Qwen2.5-1.5B-Instruct (FP16, SDPA), drafts = original 0.5B and the four *merged* distilled drafts.
* 120 held-out prompts, temperature 1, top-p 1, EOS-aware, 64-new-token cap, gamma in {2,4}, 2 paired repetitions
  (different generator seeds per repetition, identical across conditions).
* For every (draft, gamma, repetition) block and every prompt, an *adjacent* target-only run is timed with the
  same stepper code path; the order (target-first / spec-first) alternates by prompt and repetition, drafts are
  visited in forward order in repetition 0 and reverse order in repetition 1, and gamma order flips as well.
* Timing = CUDA-synchronized wall clock around prefill and decode (tokenisation excluded).
* A separate PROFILE pass re-runs the speculative sampler with synchronized timers between draft proposals,
  target verification, acceptance/residual sampling and cache rollback (it perturbs timing, so it is never used
  for throughput headlines).
* A 24-prompt math diagnostic ignores EOS and generates exactly 64 tokens (timing only).
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import CKPT, DRAFT_NAME, OUT, STUDENT_NAMES, TARGET_NAME, Settings
from .data import Prompt, encode_prompt, test_prompts
from .models import eos_ids, free, load_lm, load_tokenizer, student_path, has_weights
from .spec import HFStepper, speculative_generate, target_only_generate
from .utils import (append_jsonl, env_record, get_device, gpu_mem_gb, load_json, make_gen, now, read_jsonl,
                    reset_peak, save_json)

BENCH = OUT / "bench"


def available_drafts() -> list[str]:
    return [n for n in STUDENT_NAMES if n == "original" or has_weights(student_path(n))]


def _record(base: dict, r, mode: str) -> dict:
    d = dict(base, mode=mode, n_new=len(r.tokens), eos=bool(r.eos), truncated=not r.eos,
             t_prefill=r.t_prefill, t_decode=r.t_decode, t_total=r.t_total, rounds=r.n_rounds,
             proposed=r.proposed, examined=r.examined, accepted=r.accepted, target_passes=r.target_passes,
             draft_passes=r.draft_passes, draft_tokens_fed=r.draft_tokens_fed, k_hist=r.k_hist, g_hist=r.g_hist)
    if r.phase:
        d["phase"] = r.phase
        d["host_overhead"] = r.t_decode - sum(r.phase.values())
    return d


def _blocks_done() -> set:
    p = BENCH / "blocks.jsonl"
    return {b["key"] for b in read_jsonl(p)} if p.exists() else set()


def run_block(st: Settings, stage: str, kind: str, draft_name: str, gamma: int, rep: int, target_step, draft_step,
              prompts: list[Prompt], pids: dict, eos: tuple, order_offset: int, dev) -> None:
    """kind in {'primary','profile','diag64'}."""
    key = f"{stage}|{kind}|{draft_name}|g{gamma}|rep{rep}"
    if key in _blocks_done():
        return
    base_seed = st.ref_seed + 1000 * rep
    max_new = st.bench_new_tokens
    use_eos = eos
    sel = prompts
    if kind == "diag64":
        math = [p for p in prompts if p.domain == "math"]
        idx = sorted(random.Random(f"diag:{st.ref_seed}").sample(range(len(math)), min(st.n_diag_math, len(math))))
        sel = [math[i] for i in idx]
        use_eos = ()                                  # ignore EOS for timing only
    reset_peak()
    t_block = now()
    rows = []
    for i, p in enumerate(sel):
        base = {"stage": stage, "block": kind, "draft": draft_name, "gamma": gamma, "rep": rep, "prompt_id": p.pid,
                "domain": p.domain, "prompt_len": len(pids[p.pid]), "prompt_index": i}
        seed = base_seed + i
        spec_first = (i + rep + order_offset) % 2 == 1
        def run_t():
            return _record(base, target_only_generate(target_step, pids[p.pid], max_new, make_gen(seed, dev), eos=use_eos,
                                                      temperature=st.temperature, device=dev), "target")
        def run_s():
            return _record(base, speculative_generate(target_step, draft_step, pids[p.pid], max_new, gamma,
                                                      make_gen(seed, dev), eos=use_eos, temperature=st.temperature,
                                                      profile=(kind == "profile"), device=dev), "spec")
        if kind == "profile":
            rows.append(run_s())                      # profile pass: speculative only (target-only timing not needed)
        else:
            if spec_first:
                rs, rt = run_s(), run_t()
            else:
                rt, rs = run_t(), run_s()
            rt["pair_order"] = rs["pair_order"] = "spec_first" if spec_first else "target_first"
            rows += [rt, rs]
    append_jsonl(BENCH / "runs.jsonl", rows)
    mem = gpu_mem_gb()
    append_jsonl(BENCH / "blocks.jsonl", [{"key": key, "stage": stage, "kind": kind, "draft": draft_name, "gamma": gamma,
                                           "rep": rep, "n_prompts": len(sel), "block_seconds": now() - t_block,
                                           "peak_allocated_gb": mem["peak_allocated_gb"]}])
    sp = [r for r in rows if r["mode"] == "spec"]
    print(f"[bench] {key}: {len(sel)} prompts, {now()-t_block:.0f}s, peak {mem['peak_allocated_gb']:.2f} GB, "
          f"acc/exam={sum(r['accepted'] for r in sp)/max(1,sum(r['examined'] for r in sp)):.3f}", flush=True)


def _warmup(st, target_step, draft_step, prompts, pids, eos, dev, gammas) -> dict:
    """Warm CUDA kernels / allocator for every code path that will be timed.  Returns timings (warm-setup)."""
    times = []
    for w in range(3):
        p = prompts[w % len(prompts)]
        t0 = now()
        target_only_generate(target_step, pids[p.pid], 16, make_gen(1, dev), eos=eos, device=dev)
        for g in gammas:
            speculative_generate(target_step, draft_step, pids[p.pid], 16, g, make_gen(1, dev), eos=eos, device=dev)
        speculative_generate(target_step, draft_step, pids[p.pid], 16, gammas[0], make_gen(1, dev), eos=eos,
                             profile=True, device=dev)
        times.append(now() - t0)
    return {"warmup_seconds_per_round": times}


def run_benchmarks(st: Settings, stage: str, drafts: list[str], kinds=("primary", "profile", "diag64")) -> None:
    """stage 'baseline': original draft only; stage 'final': counterbalanced run over all drafts."""
    BENCH.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    tok = load_tokenizer("target")
    eos = eos_ids(tok)
    prompts = test_prompts(st)
    pids = {p.pid: encode_prompt(tok, p.text) for p in prompts}
    reset_peak()
    target = load_lm(TARGET_NAME, dev)
    t_step = HFStepper(target)
    mem_target_loaded = gpu_mem_gb()["allocated_gb"]
    # target-only peak memory (no draft resident), measured on the longest prompts
    if not (BENCH / "target_only_memory.json").exists():
        reset_peak()
        longest = sorted(prompts, key=lambda p: -len(pids[p.pid]))[:3]
        for p in longest:
            target_only_generate(t_step, pids[p.pid], st.bench_new_tokens, make_gen(1, dev), eos=(), device=dev)
        save_json(BENCH / "target_only_memory.json", {"target_weights_gb": mem_target_loaded,
                                                      "target_only_peak_allocated_gb": gpu_mem_gb()["peak_allocated_gb"]})
    save_json(BENCH / f"env_{stage}.json", env_record({"stage": stage, "n_prompts": len(prompts),
                                                        "attn_implementation": getattr(target.config, "_attn_implementation", "sdpa")}))
    n_rep = st.bench_reps
    order_cache = {}
    for rep in range(n_rep):
        dorder = list(drafts) if rep % 2 == 0 else list(reversed(drafts))        # counterbalance draft order
        for di, dname in enumerate(dorder):
            todo = [(k, g) for k in kinds for g in (st.gammas if rep % 2 == 0 else tuple(reversed(st.gammas)))
                    if k != "profile" or rep == 0]
            todo = [(k, g) for k, g in todo if f"{stage}|{k}|{dname}|g{g}|rep{rep}" not in _blocks_done()]
            if not todo:
                continue
            t0 = now()
            draft = load_lm(student_path(dname), dev)
            d_step = HFStepper(draft)
            load_s = now() - t0
            if dname not in order_cache:
                order_cache[dname] = _warmup(st, t_step, d_step, prompts, pids, eos, dev, st.gammas)
                order_cache[dname]["draft_load_seconds"] = load_s
                save_json(BENCH / f"warmup_{stage}_{dname}.json", order_cache[dname])
            for kind, g in todo:
                run_block(st, stage, kind, dname, g, rep, t_step, d_step, prompts, pids, eos,
                          order_offset=di, dev=dev)
            del draft, d_step
            free()
    del target
    free()


# ============================================================================== isolated step costs
def _time_calls(fn, reps: int, warm: int = 5) -> dict:
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = now()
        fn()
        ts.append(now() - t0)
    a = np.array(ts)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std()), "n": int(len(a))}


def measure_step_costs(st: Settings, drafts: list[str], force: bool = False) -> dict:
    """Isolated single-token decode cost of every model, and target verification cost for (gamma+1) tokens,
    at several cached-context lengths.  Also times one *unmerged* LoRA adapter model (wrapper overhead)."""
    path = BENCH / "step_costs.json"
    if path.exists() and not force:
        old = load_json(path)
        have_drafts = set(old.get("draft_step", {}))
        need_adapter = any(d != "original" for d in drafts)
        if set(drafts) <= have_drafts and (not need_adapter or old.get("unmerged_adapter_step")):
            return old                     # cached measurement already covers every requested draft
    dev = get_device()
    g = torch.Generator().manual_seed(6304)
    V = 512 if load_tokenizer().vocab_size == 512 else 150000
    ids_full = torch.randint(1000 if V > 1000 else 10, min(V, 50000), (max(st.cost_lengths) + 16,), generator=g).to(dev)
    out = {"lengths": list(st.cost_lengths), "reps": st.cost_reps, "target_step": {}, "target_verify": {},
           "draft_step": {}, "unmerged_adapter_step": {}}

    def step_cost(model, L, n_tokens):
        stp = HFStepper(model)
        stp.reset()
        stp.forward(ids_full[: L - 1], keep_logits=False)
        inp = ids_full[L - 1: L - 1 + n_tokens]

        def fn():
            stp.forward(inp)
            stp.crop(L - 1)
        return _time_calls(fn, st.cost_reps)

    target = load_lm(TARGET_NAME, dev)
    for L in st.cost_lengths:
        out["target_step"][str(L)] = step_cost(target, L, 1)
        for gm in st.gammas:
            out["target_verify"][f"{gm}|{L}"] = step_cost(target, L, gm + 1)
    del target
    free()
    for dn in drafts:
        m = load_lm(student_path(dn), dev)
        out["draft_step"][dn] = {str(L): step_cost(m, L, 1) for L in st.cost_lengths}
        del m
        free()
    # unmerged adapter (wrapper overhead) for one trained student
    for dn in drafts:
        if dn == "original":
            continue
        try:
            from peft import PeftModel
            from .distill import distill_dir
            method, seed = dn.split("_")
            base = load_lm(DRAFT_NAME, dev)
            pm = PeftModel.from_pretrained(base, str(distill_dir(method, int(seed)) / "adapter")).eval()
            out["unmerged_adapter_step"][dn] = {str(L): step_cost(pm, L, 1) for L in st.cost_lengths}
            del pm, base
            free()
        except Exception as e:           # pragma: no cover
            out["unmerged_adapter_step"][dn] = {"error": repr(e)}
        break                              # one adapter is enough ("time one unmerged adapter")
    save_json(path, out)
    return out


# ============================================================================== cost model
def predicted_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float):
    """Smallest alpha in [0,1] with 1 + sum_{j<=gamma} alpha^j > gamma*c + v, or None if it does not exist."""
    thr = gamma * c + v
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1))
    if f(1.0) <= thr:
        return None
    if f(0.0) > thr:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if f(mid) > thr:
            hi = mid
        else:
            lo = mid
    return hi
