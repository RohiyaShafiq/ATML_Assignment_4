"""Step 1b: validation of the speculative sampler and cache handling on the *real* Qwen models (GPU).

Checks (all reported, none silently skipped):
  * target/draft token IDs and chat-template outputs agree on the 120 test prompts; vocab dims equal
  * split-prefill equivalence (prefill(prompt[:-1]) + decode(last) == full forward) and chunked prefill
  * cache-position consistency / rollback: after sampling with several gamma, the cached next-token logits
    of both models equal a fresh full forward over the emitted sequence
  * draft == target (self-draft) accepts ~everything and exercises the fully-accepted + bonus path
  * variable proposal lengths, cap truncation (max_new in {1,2,3}), EOS stop, one-token rounds
  * left-padded batched sampler == unpadded single-sequence decoding (greedy), since that code is used for
    bulk teacher responses / QA
"""
from __future__ import annotations

from pathlib import Path

import torch

from .config import DRAFT_NAME, TARGET_NAME, Settings
from .data import encode_prompt, test_prompts
from .models import eos_ids, free, load_lm, load_tokenizer
from .sampling import batched_sample
from .spec import HFStepper, speculative_generate, target_only_generate
from .utils import get_device, make_gen, save_json


def _tv(a, b):
    return float(0.5 * (torch.softmax(a.float(), -1) - torch.softmax(b.float(), -1)).abs().sum())


@torch.inference_mode()
def run(st: Settings, outdir: Path) -> dict:
    dev = get_device()
    tok, tok_d = load_tokenizer("target"), load_tokenizer("draft")
    eos = eos_ids(tok)
    prompts = test_prompts(st)
    pids = {p.pid: encode_prompt(tok, p.text) for p in prompts}
    target, draft = load_lm(TARGET_NAME, dev), load_lm(DRAFT_NAME, dev)
    res: dict = {}

    # ---- 1. tokenizer / template / vocabulary agreement
    mism = sum(encode_prompt(tok_d, p.text) != pids[p.pid] for p in prompts)
    probes = ["Example 123", "Hello there", "A complicated example with 𝜋"]
    res["tokenizer"] = {"n_prompts": len(prompts), "chat_template_id_mismatches": int(mism),
                        "probe_encode_equal": all(tok.encode(s) == tok_d.encode(s) for s in probes),
                        "eos_ids": list(eos), "target_vocab_size": target.config.vocab_size,
                        "draft_vocab_size": draft.config.vocab_size,
                        "vocab_equal": target.config.vocab_size == draft.config.vocab_size,
                        "attn_implementation": getattr(target.config, "_attn_implementation", None)}

    # ---- 2. split-prefill equivalence + chunked prefill
    sp = []
    for name, model in (("target", target), ("draft", draft)):
        for p in prompts[:: max(1, len(prompts) // 6)][:6]:
            ids = torch.tensor(pids[p.pid], device=dev)
            full = model(input_ids=ids[None]).logits[0, -1].float()
            s = HFStepper(model); s.reset()
            s.forward(ids[:-1], keep_logits=False)
            split = s.forward(ids[-1:])[-1]
            c = HFStepper(model); c.reset()
            for i in range(0, len(ids) - 1, 7):                     # chunked prefill, then last token
                c.forward(ids[i:min(i + 7, len(ids) - 1)], keep_logits=False)
            chunk = c.forward(ids[-1:])[-1]
            sp.append({"model": name, "prompt": p.pid, "split_max_abs": float((full - split).abs().max()),
                       "split_tv": _tv(full, split), "chunked_max_abs": float((full - chunk).abs().max()),
                       "chunked_tv": _tv(full, chunk), "argmax_equal": bool(full.argmax() == split.argmax() == chunk.argmax()),
                       "cache_len_ok": s.length == len(ids) and c.length == len(ids)})
    res["split_prefill"] = {"rows": sp, "max_tv": max(max(r["split_tv"], r["chunked_tv"]) for r in sp),
                            "all_cache_len_ok": all(r["cache_len_ok"] for r in sp)}

    # ---- 3. cache rollback / position consistency after speculative sampling
    t_step, d_step = HFStepper(target), HFStepper(draft)
    cons = []
    for gamma in (1, 2, 4, 7):
        for p in (prompts[0], prompts[1], prompts[len(prompts) // 2], prompts[-1]):
            r = speculative_generate(t_step, d_step, pids[p.pid], 40, gamma, make_gen(100 + gamma, dev), eos=eos, device=dev)
            seq = pids[p.pid] + r.tokens
            ok_len = t_step.length == len(seq) - 1 and d_step.length <= len(seq) - 1
            # cached next-token logits vs fresh forward
            t_log = t_step.forward(torch.tensor(seq[-1:], device=dev))[-1]
            t_ref = target(input_ids=torch.tensor([seq], device=dev)).logits[0, -1].float()
            d_log = d_step.forward(torch.tensor(seq[d_step.length:], device=dev))[-1]
            d_ref = draft(input_ids=torch.tensor([seq], device=dev)).logits[0, -1].float()
            cons.append({"gamma": gamma, "prompt": p.pid, "n_new": len(r.tokens), "rounds": r.n_rounds,
                         "cache_len_ok": bool(ok_len), "target_tv": _tv(t_log, t_ref), "draft_tv": _tv(d_log, d_ref),
                         "mean_accepted_per_round": r.accepted / max(1, r.n_rounds)})
    res["rollback_consistency"] = {"rows": cons, "max_target_tv": max(c["target_tv"] for c in cons),
                                   "max_draft_tv": max(c["draft_tv"] for c in cons),
                                   "all_cache_len_ok": all(c["cache_len_ok"] for c in cons),
                                   "rounds_with_rejection_exercised": any(c["mean_accepted_per_round"] < c["gamma"] for c in cons)}

    # ---- 4. self-draft: fully accepted rounds + bonus token path
    self_step = HFStepper(target)
    acc = exa = full_rounds = rounds = 0
    for p in prompts[:5]:
        r = speculative_generate(t_step, self_step, pids[p.pid], 32, 4, make_gen(7, dev), eos=(), device=dev)
        acc += r.accepted; exa += r.examined
        full_rounds += sum(1 for k, g in zip(r.k_hist, r.g_hist) if k == g); rounds += len(r.k_hist)
    res["self_draft"] = {"accepted_over_examined": acc / max(1, exa), "fully_accepted_rounds": full_rounds,
                         "rounds": rounds, "pass": (acc / max(1, exa)) > 0.95 and full_rounds > 0}

    # ---- 5. truncation / EOS / one-token rounds
    trunc = []
    for cap in (1, 2, 3, 5):
        for gamma in (1, 4):
            r = speculative_generate(t_step, d_step, pids[prompts[0].pid], cap, gamma, make_gen(5, dev), eos=(), device=dev)
            trunc.append({"cap": cap, "gamma": gamma, "n": len(r.tokens), "ok": len(r.tokens) == cap,
                          "draft_passes": r.draft_passes, "target_passes": r.target_passes})
    short = [p for p in prompts if p.domain.startswith("short")][:6]
    eos_rows = []
    for p in short:
        r = speculative_generate(t_step, d_step, pids[p.pid], 64, 4, make_gen(9, dev), eos=eos, device=dev)
        eos_rows.append({"prompt": p.pid, "n": len(r.tokens), "ended_by_eos": r.eos,
                         "no_token_after_eos": all(t not in eos for t in r.tokens[:-1]),
                         "last_is_eos": (r.tokens[-1] in eos) if r.tokens else None})
    res["truncation"] = {"rows": trunc, "all_exact_cap": all(t["ok"] for t in trunc)}
    res["eos"] = {"rows": eos_rows, "all_no_token_after_eos": all(e["no_token_after_eos"] for e in eos_rows),
                  "n_ended_by_eos": sum(e["ended_by_eos"] for e in eos_rows)}

    # ---- 6. padded batched sampler vs single-sequence decoding (greedy)
    sel = sorted(prompts, key=lambda p: len(pids[p.pid]))
    sel = [sel[0], sel[len(sel) // 2], sel[-1]]
    batch = batched_sample(target, [pids[p.pid] for p in sel], 6, None, eos, eos[1], greedy=True, device=dev)
    agree = []
    for p, b in zip(sel, batch):
        s = HFStepper(target); s.reset()
        ids = pids[p.pid]
        s.forward(torch.tensor(ids[:-1], device=dev), keep_logits=False)
        cur = torch.tensor(ids[-1:], device=dev); toks = []
        for _ in range(len(b["tokens"])):
            cur = s.forward(cur)[-1].argmax().view(1); toks.append(int(cur))
        agree.append({"prompt": p.pid, "prompt_len": len(ids), "first_token_equal": toks[:1] == b["tokens"][:1],
                      "prefix_equal_len": next((i for i, (a, c) in enumerate(zip(toks, b["tokens"])) if a != c), len(toks))})
    res["padded_batch_vs_single"] = {"rows": agree, "all_first_tokens_equal": all(a["first_token_equal"] for a in agree)}

    ok = [res["tokenizer"]["chat_template_id_mismatches"] == 0, res["tokenizer"]["vocab_equal"],
          res["split_prefill"]["max_tv"] < 0.05, res["split_prefill"]["all_cache_len_ok"],
          res["rollback_consistency"]["all_cache_len_ok"], res["rollback_consistency"]["max_target_tv"] < 0.05,
          res["rollback_consistency"]["max_draft_tv"] < 0.05, res["self_draft"]["pass"],
          res["truncation"]["all_exact_cap"], res["eos"]["all_no_token_after_eos"],
          res["padded_batch_vs_single"]["all_first_tokens_equal"]]
    res["PASS"] = bool(all(ok))
    res["checks"] = [bool(x) for x in ok]
    save_json(outdir / "real_model_sampler_tests.json", res)
    print("[real tests] PASS" if res["PASS"] else f"[real tests] FAIL {res['checks']}", flush=True)
    del target, draft
    free()
    return res
