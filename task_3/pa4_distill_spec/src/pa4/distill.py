"""Steps 3-4: off-policy and on-policy forward-KL distillation of the 0.5B draft with LoRA.

Both methods optimise the identical objective
    L(phi; H) = 1/|H| sum_{h in H} KL( p_T(.|h) || q_phi(.|h) )          (full 151,936-way vocabulary)
and differ only in where the supervised prefixes H come from:
  off-policy : fixed, frozen teacher-sampled responses (prepared once, cycled deterministically)
  on-policy  : responses sampled from the *current* student; the teacher only scores them.
Both consume exactly `quota_math + quota_short` teacher-scored response tokens, use microbatch 1 and one
optimizer update per `update_tokens` scored tokens.
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import torch

from .config import DRAFT_NAME, OUT, TARGET_NAME, Settings
from .data import Schedule, encode_prompt, train_pools
from .models import eos_ids, load_lm, load_tokenizer, make_student_lora, param_count, revisions
from .sampling import batched_sample
from .spec import HFStepper, target_only_generate
from .utils import (Timer, append_jsonl, env_record, get_device, gpu_mem_gb, load_json, make_gen, model_dtype,
                    now, read_jsonl, reset_peak, save_json, write_jsonl)


def distill_dir(method: str, seed: int) -> Path:
    return OUT / "distill" / f"{method}_{seed}"


def pool_path(seed: int) -> Path:
    return OUT / "distill" / f"teacher_pool_seed{seed}.jsonl.gz"


def forward_kl(t_logits: torch.Tensor, s_logits: torch.Tensor) -> torch.Tensor:
    """Per-position KL(p_T || q_phi) over the full vocabulary, in FP32.  Inputs [n, V]."""
    lp = torch.log_softmax(t_logits.float(), -1)
    lq = torch.log_softmax(s_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


# ============================================================================== off-policy teacher pool
def prepare_teacher_pool(st: Settings, seed: int, tok=None) -> dict:
    """Frozen collection of teacher responses (temperature 1, top-p 1, response caps) following the
    method-independent prompt schedule, until each category's token quota is covered.  Generation time is
    recorded because it is part of the off-policy method's total cost."""
    path = pool_path(seed)
    meta_path = path.with_suffix("").with_suffix(".meta.json")
    if path.exists() and meta_path.exists():
        return load_json(meta_path)
    dev = get_device()
    tok = tok or load_tokenizer("target")
    eos = eos_ids(tok)
    teacher = load_lm(TARGET_NAME, dev)
    pools = train_pools()
    sched = Schedule(seed, pools, st)
    caps = {"math": st.cap_math, "short": st.cap_short}
    quota = {"math": st.quota_math, "short": st.quota_short}
    bsz = {"math": 16, "short": 64}
    rows, gen_seconds, tokens_generated = [], 0.0, 0
    for cat in ("math", "short"):
        covered = 0
        while covered < quota[cat]:
            batch = [sched.take(cat) for _ in range(bsz[cat])]
            k0 = batch[0][0]
            prompts = [encode_prompt(tok, p.text) for _, p in batch]
            rseed = seed * 1_000_003 + (0 if cat == "math" else 500_000) + k0
            t0 = now()
            outs = batched_sample(teacher, prompts, caps[cat], make_gen(rseed, dev), eos, eos[1],
                                  temperature=st.temperature, device=dev)
            gen_seconds += now() - t0
            for (k, p), o in zip(batch, outs):
                toks = o["tokens"]
                rows.append({"category": cat, "k": k, "source_id": p.pid, "rollout_seed": rseed,
                             "batch_first_k": k0, "response_ids": toks, "n_tokens": len(toks),
                             "termination": "eos" if o["eos"] else "length"})
                covered += len(toks)
                tokens_generated += len(toks)
        print(f"[pool seed {seed}] {cat}: {covered} tokens in {sum(1 for r in rows if r['category']==cat)} responses",
              flush=True)
    write_jsonl(path, rows)
    meta = {"seed": seed, "teacher_generation_seconds": gen_seconds, "tokens_generated": tokens_generated,
            "n_responses": len(rows), "per_category_responses": {c: sum(1 for r in rows if r["category"] == c)
                                                                 for c in ("math", "short")},
            "temperature": st.temperature, "top_p": st.top_p, "caps": caps, "batch_sizes": bsz}
    save_json(meta_path, meta)
    del teacher
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return meta


def _load_pool(seed: int) -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = {"math": [], "short": []}
    for r in read_jsonl(pool_path(seed)):
        pool[r["category"]].append(r)
    for c in pool:
        pool[c].sort(key=lambda r: r["k"])
    return pool


# ============================================================================== training
def train(st: Settings, method: str, seed: int, force: bool = False) -> dict:
    assert method in ("off", "on")
    d = distill_dir(method, seed)
    def _complete(d):
        a = d / "adapter"
        return ((d / "DONE").exists() and (d / "summary.json").exists() and (a / "adapter_config.json").exists()
                and (a / "adapter_model.safetensors").exists() and (a / "adapter_model.safetensors").stat().st_size > 0)
    if _complete(d) and not force:
        print(f"[train] {method}_{seed} already done"); return load_json(d / "summary.json")
    d.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    cuda = dev.type == "cuda"
    tok = load_tokenizer("target")
    eos = eos_ids(tok)
    cost: dict[str, float] = defaultdict(float)
    pool_meta = None
    if method == "off":
        pool_meta = prepare_teacher_pool(st, seed, tok)
        cost["teacher_response_generation"] = pool_meta["teacher_generation_seconds"]
        pool = _load_pool(seed)

    teacher = load_lm(TARGET_NAME, dev)
    student = make_student_lora(st, seed, dev)
    params = [p for p in student.parameters() if p.requires_grad]
    pc = {"student_total_params_incl_adapter": sum(p.numel() for p in student.parameters()),
          "adapter_trainable_params": sum(p.numel() for p in params),
          "teacher_params": sum(p.numel() for p in teacher.parameters())}
    pc["frozen_student_backbone_params"] = pc["student_total_params_incl_adapter"] - pc["adapter_trainable_params"]
    assert all(p.dtype == torch.float32 for p in params), "adapters must be FP32"
    opt = torch.optim.AdamW(params, lr=st.lr, weight_decay=st.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    pools = train_pools()
    sched = Schedule(seed, pools, st)
    quota = {"math": st.quota_math, "short": st.quota_short}
    caps = {"math": st.cap_math, "short": st.cap_short}
    scored = {"math": 0, "short": 0}
    rollout_stepper = HFStepper(student, autocast=True)
    torch.manual_seed(seed)
    reset_peak()
    t_start = now()

    pres_rows, upd_rows = [], []
    acc_tok, acc_loss, n_upd, n_skipped, n_nonfinite, pidx = 0, 0.0, 0, 0, 0, 0

    def do_update():
        nonlocal acc_tok, acc_loss, n_upd, n_skipped
        with Timer(cost, "optimizer_update"):
            scaler.unscale_(opt)                                   # unscale BEFORE clipping
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(st.update_tokens / acc_tok)        # normalise by supervised tokens in this update
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, st.clip))
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped = bool(cuda and scaler.get_scale() < old)
            opt.zero_grad(set_to_none=True)
        n_upd += 1
        n_skipped += int(skipped)
        upd_rows.append({"update": n_upd, "tokens": acc_tok, "mean_kl": acc_loss / acc_tok, "lr": st.lr,
                         "grad_norm": gnorm, "skipped_or_overflow": skipped, "grad_scale": scaler.get_scale(),
                         "scored_math": scored["math"], "scored_short": scored["short"],
                         "scored_total": scored["math"] + scored["short"], "elapsed_s": now() - t_start})
        acc_tok, acc_loss = 0, 0.0

    while True:
        cat = Schedule.next_category(scored, quota)
        if cat is None:
            break
        k, prompt = sched.take(cat)
        pids = encode_prompt(tok, prompt.text)
        # ---------------------------------------------------------------- obtain the response
        if method == "off":
            ent = pool[cat][k % len(pool[cat])]
            resp, term, rseed = ent["response_ids"], ent["termination"], ent["rollout_seed"]
        else:
            rseed = seed * 1_000_003 + pidx
            with Timer(cost, "student_rollout_generation"):
                r = target_only_generate(rollout_stepper, pids, caps[cat], make_gen(rseed, dev), eos=eos,
                                         temperature=st.temperature, device=dev)
            resp, term = r.tokens, ("eos" if r.eos else "length")
        # ---------------------------------------------------------------- how much may be scored
        remaining = quota[cat] - scored[cat]
        n_score = min(len(resp), remaining)
        truncated = n_score < len(resp)
        x = torch.tensor([pids + resp[: n_score - 1]], dtype=torch.long, device=dev)
        with Timer(cost, "teacher_scoring"):
            with torch.inference_mode():
                t_logits = teacher(input_ids=x, logits_to_keep=n_score).logits[0].float()
        with Timer(cost, "student_forward_backward"):
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                s_logits = student(input_ids=x, logits_to_keep=n_score).logits[0].float()
            kl = forward_kl(t_logits, s_logits)
            loss_sum = kl.sum()
            finite = bool(torch.isfinite(loss_sum))
            if not finite:
                n_nonfinite += 1
            scaler.scale(loss_sum / st.update_tokens).backward()
        acc_tok += n_score
        acc_loss += float(loss_sum.detach()) if finite else 0.0
        scored[cat] += n_score
        pres_rows.append({"presentation": pidx, "category": cat, "k_in_category": k, "source_id": prompt.pid,
                          "rollout_seed": rseed, "response_len": len(resp), "n_scored": n_score,
                          "truncated_at_quota": truncated, "termination": term, "response_ids": resp[:n_score],
                          "nonfinite_loss": not finite})
        pidx += 1
        if acc_tok >= st.update_tokens:
            do_update()
        if pidx % 50 == 0:
            print(f"[{method}_{seed}] pres {pidx} scored {scored} updates {n_upd} "
                  f"kl {upd_rows[-1]['mean_kl'] if upd_rows else float('nan'):.4f} "
                  f"elapsed {now()-t_start:.0f}s", flush=True)
    if acc_tok > 0:
        do_update()                                               # short final update
    total_s = now() - t_start
    # ---------------------------------------------------------------- save
    student.save_pretrained(str(d / "adapter"))
    write_jsonl(d / "presentations.jsonl.gz", pres_rows)
    write_jsonl(d / "updates.jsonl", upd_rows)
    resp_len = {c: [r["response_len"] for r in pres_rows if r["category"] == c] for c in ("math", "short")}
    summary = {
        "method": method, "seed": seed, "quota": quota, "scored_tokens": scored,
        "n_presentations": pidx, "n_optimizer_updates": n_upd, "skipped_or_overflowed_updates": n_skipped,
        "nonfinite_microbatches": n_nonfinite, "param_counts": pc,
        "cost_seconds": dict(cost), "total_wall_seconds_training_loop": total_s,
        "total_cost_seconds_incl_offline_prep": total_s + (cost.get("teacher_response_generation", 0.0)),
        "peak_gpu_gb": gpu_mem_gb()["peak_allocated_gb"],
        "mean_response_len": {c: (sum(v) / len(v) if v else None) for c, v in resp_len.items()},
        "n_truncated_at_quota": sum(r["truncated_at_quota"] for r in pres_rows),
        "terminations": {t: sum(r["termination"] == t for r in pres_rows) for t in ("eos", "length")},
        "lr": st.lr, "pool_meta": pool_meta, "env": env_record(),
        "first5_updates_kl": [u["mean_kl"] for u in upd_rows[:5]], "last5_updates_kl": [u["mean_kl"] for u in upd_rows[-5:]],
    }
    save_json(d / "summary.json", summary)
    (d / "DONE").write_text("ok")
    print(f"[train] {method}_{seed} done: {n_upd} updates, {total_s:.0f}s, skipped={n_skipped}", flush=True)
    del teacher, student
    if cuda:
        torch.cuda.empty_cache()
    return summary


def merge(st: Settings, method: str, seed: int, force: bool = False) -> dict:
    from .config import CKPT
    from .models import merge_adapter, has_weights
    d = distill_dir(method, seed)
    out = CKPT / f"merged_{method}_{seed}"
    stats_path = d / "merge_stats.json"
    if stats_path.exists() and has_weights(out) and not force:
        return load_json(stats_path)
    stats = merge_adapter(d / "adapter", out)
    stats.update({"method": method, "seed": seed, "merged_checkpoint": str(out)})
    save_json(stats_path, stats)
    print(f"[merge] {method}_{seed}: max|dlogit|={stats['max_abs_logit_err']:.3e} "
          f"mean TV={stats['mean_tv_between']:.2e}", flush=True)
    return stats
