"""Step 7 (part): standalone answer quality of each draft *as a model* (never from speculative output).

Mathematics: 512-token cap, answer extraction (\\boxed > 'answer is' > last number), truncated / unextractable
responses are flagged.  Extraction: 32-token cap, exact-match and contains-answer scoring.
Decoding: temperature-1 sampling (two seeded repetitions, same protocol as the speed benchmark) and greedy.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import OUT, TARGET_NAME, Settings
from .data import Prompt, encode_prompt, extract_math_answer, score_short, test_prompts
from .models import eos_ids, free, load_lm, load_tokenizer, student_path
from .sampling import batched_sample
from .utils import append_jsonl, get_device, make_gen, paired_bootstrap, read_jsonl

QA = OUT / "qa"


def _done(model: str, mode: str, rep: int) -> bool:
    p = QA / "results.jsonl"
    if not p.exists():
        return False
    return any(r["model"] == model and r["mode"] == mode and r["rep"] == rep for r in read_jsonl(p))


def run_qa(st: Settings, models: list[str]) -> None:
    QA.mkdir(parents=True, exist_ok=True)
    dev = get_device()
    tok = load_tokenizer("target")
    eos = eos_ids(tok)
    prompts = test_prompts(st)
    pids = {p.pid: encode_prompt(tok, p.text) for p in prompts}
    plan = [("greedy", 0)] + [("temp1", r) for r in range(st.bench_reps)]
    for mname in models:
        todo = [(m, r) for m, r in plan if not _done(mname, m, r)]
        if not todo:
            continue
        model = load_lm(TARGET_NAME if mname == "teacher" else student_path(mname), dev)
        for mode, rep in todo:
            rows = []
            for cat, cap, bs in (("math", st.qa_cap_math, 20), ("short", st.qa_cap_short, 60)):
                sub = [p for p in prompts if p.category == cat]
                for b0 in range(0, len(sub), bs):
                    batch = sub[b0:b0 + bs]
                    gen = make_gen(st.ref_seed + 1000 * rep + b0 + (0 if cat == "math" else 777), dev)
                    outs = batched_sample(model, [pids[p.pid] for p in batch], cap, gen, eos, eos[1],
                                          temperature=st.temperature, greedy=(mode == "greedy"), device=dev)
                    for p, o in zip(batch, outs):
                        text = tok.decode(o["tokens"], skip_special_tokens=True)
                        r = {"model": mname, "mode": mode, "rep": rep, "prompt_id": p.pid, "domain": p.domain,
                             "n_tokens": len(o["tokens"]), "eos": o["eos"], "truncated": not o["eos"],
                             "response": text, "gold": p.gold}
                        if cat == "math":
                            pred = extract_math_answer(text)
                            r.update({"pred": pred, "unextractable": pred is None,
                                      "correct": (pred is not None and abs(float(pred) - float(p.gold)) < 1e-6)})
                        else:
                            s = score_short(text, p.gold)
                            r.update({"pred": text.strip(), "unextractable": False, "correct": s["exact"],
                                      "contains": s["contains"], "n_words": s["n_words"]})
                        rows.append(r)
            append_jsonl(QA / "results.jsonl", rows)
            acc = np.mean([r["correct"] for r in rows if r["domain"] == "math"])
            print(f"[qa] {mname} {mode} rep{rep}: math acc {acc:.3f}", flush=True)
        del model
        free()


def summarize_qa(st: Settings) -> pd.DataFrame:
    df = pd.DataFrame(read_jsonl(QA / "results.jsonl"))
    df["contains"] = df["contains"].fillna(df["correct"]).astype(bool)
    out = []
    for (m, mode, dom), d in df.groupby(["model", "mode", "domain"]):
        per_prompt = d.groupby("prompt_id").agg(correct=("correct", "mean"), contains=("contains", "mean"),
                                                trunc=("truncated", "mean"), unex=("unextractable", "mean"),
                                                ntok=("n_tokens", "mean"))
        ci = paired_bootstrap([per_prompt["correct"].values], lambda x: x.mean(), n_boot=st.n_boot)
        out.append({"model": m, "mode": mode, "domain": dom, "n_prompts": len(per_prompt),
                    "accuracy": ci["estimate"], "acc_lo": ci["lo"], "acc_hi": ci["hi"],
                    "contains_answer": per_prompt["contains"].mean(), "truncated_frac": per_prompt["trunc"].mean(),
                    "unextractable_frac": per_prompt["unex"].mean(), "mean_tokens": per_prompt["ntok"].mean()})
    res = pd.DataFrame(out)
    res.to_csv(QA / "qa_summary.csv", index=False)
    return res
