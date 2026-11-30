"""Step 5 + consistency controls: prefix banks, next-token distribution alignment metrics.

Banks
-----
provided (from scripts/setup_data.py --prefix-banks):  teacher, original_draft
generated here (student-written samplers, same record format and position-selection rule):
    exact_spec_original_gamma4    exact speculative sampling, original 0.5B draft, gamma=4
    own_<student>                 each trained student sampling from its own policy (producing checkpoint recorded)
    pure_teacher, pure_original_draft   control banks sampled with *no* repetition penalty (see README: the
                                  provided generator inherits Qwen's repetition_penalty=1.1 from generation_config)

Every student is evaluated on identical prefix IDs; each saved position is one scored token, so all means are
token-weighted.  Wide table: one row per (bank, prompt, position) with `metric__student` columns.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import DRAFT_NAME, OUT, STUDENT_NAMES, TARGET_NAME, Settings
from .data import (BANK_PATH, Prompt, domain_of, encode_prompt, group_bank, load_banks, position_bin,
                   select_positions, test_prompts, verify_prefix_slices)
from .models import eos_ids, load_lm, load_tokenizer, student_path, has_weights
from .spec import HFStepper, speculative_generate, target_only_generate
from .utils import get_device, make_gen, now, paired_bootstrap, read_jsonl, save_json, write_jsonl

BANK_DIR = OUT / "banks"
ALIGN_DIR = OUT / "alignment"


# ============================================================================== bank generation
def _bank_seed(name: str, j: int, ref: int = 6304) -> int:
    return ref + 10007 * j + (zlib.crc32(name.encode()) % 100_003)


def _records(name, pid, prompt_text, seq, st, seed, extra=None):
    recs = []
    for pos in select_positions(len(seq), pid, name, st):
        r = {"prompt_id": pid, "domain": "math" if pid.startswith("GSM8K") else "short", "bank": name,
             "position": pos, "prompt": prompt_text, "response_prefix_token_ids": seq[: pos - 1],
             "source_length": len(seq), "source_generation_seed": seed}
        if extra:
            r.update(extra)
        recs.append(r)
    return recs


def generate_bank(st: Settings, name: str, kind: str, model_path: str, prompts: list[Prompt], tok,
                  checkpoint_label: str, draft_path: str | None = None, gamma: int = 4, force=False) -> Path:
    """kind: 'single' (ancestral sampling from model_path) or 'spec' (exact speculative sampling with
    target=model_path, draft=draft_path)."""
    path = BANK_DIR / f"{name}.jsonl.gz"
    if path.exists() and not force:
        return path
    dev = get_device()
    eos = eos_ids(tok)
    target = load_lm(model_path, dev)
    tstep = HFStepper(target)
    draft = load_lm(draft_path, dev) if kind == "spec" else None
    dstep = HFStepper(draft) if draft is not None else None
    rows, acc, exa, n_out = [], 0, 0, 0
    t0 = now()
    for j, p in enumerate(prompts):
        pids = encode_prompt(tok, p.text)
        seed = _bank_seed(name, j)
        gen = make_gen(seed, dev)
        if kind == "single":
            r = target_only_generate(tstep, pids, st.bank_cap, gen, eos=eos, temperature=st.temperature, device=dev)
        else:
            r = speculative_generate(tstep, dstep, pids, st.bank_cap, gamma, gen, eos=eos,
                                     temperature=st.temperature, device=dev)
            acc += r.accepted; exa += r.examined
        n_out += len(r.tokens)
        rows.extend(_records(name, p.pid, p.text, r.tokens, st, seed,
                             {"producing_checkpoint": checkpoint_label, "terminated_by_eos": r.eos}))
        if (j + 1) % 20 == 0:
            print(f"[bank {name}] {j+1}/{len(prompts)}", flush=True)
    write_jsonl(path, rows)
    save_json(BANK_DIR / f"{name}.meta.json", {
        "name": name, "kind": kind, "producing_checkpoint": checkpoint_label, "gamma": gamma if kind == "spec" else None,
        "target": model_path, "draft": draft_path, "n_prompts": len(prompts), "n_records": len(rows),
        "output_tokens": n_out, "accepted_over_examined": (acc / exa if exa else None), "seconds": now() - t0,
        "temperature": st.temperature, "top_p": st.top_p, "repetition_penalty": 1.0,
        "seed_rule": "6304 + 10007*prompt_index + crc32(bank_name) % 100003"})
    del target, draft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return path


def build_all_banks(st: Settings, include_pure: bool = True) -> dict:
    tok = load_tokenizer("target")
    prompts = test_prompts(st)
    made = {}
    avail = [n for n in STUDENT_NAMES if n == "original" or has_weights(student_path(n))]
    made["exact_spec_original_gamma4"] = generate_bank(
        st, "exact_spec_original_gamma4", "spec", TARGET_NAME, prompts, tok, "original_draft+target_exact_spec_g4",
        draft_path=DRAFT_NAME, gamma=4)
    for n in avail:
        if n == "original":
            continue
        made[f"own_{n}"] = generate_bank(st, f"own_{n}", "single", student_path(n), prompts, tok, f"merged_{n}")
    if include_pure:
        made["pure_teacher"] = generate_bank(st, "pure_teacher", "single", TARGET_NAME, prompts, tok, TARGET_NAME)
        made["pure_original_draft"] = generate_bank(st, "pure_original_draft", "single", DRAFT_NAME, prompts, tok,
                                                    DRAFT_NAME)
    # smoke-test convenience: if the provided banks do not exist, stand-ins are generated with the same
    # records format so that the pipeline can be exercised.  They are NOT the course banks.
    if not BANK_PATH.exists():
        print("[banks] provided prefix_banks_locked.jsonl.gz not found -> using pure_* banks as teacher/original_draft")
    return made


def collect_banks(st: Settings) -> dict[str, list[dict]]:
    """All banks available for evaluation, keyed by bank name."""
    banks: dict[str, list[dict]] = {}
    if BANK_PATH.exists():
        banks.update(load_banks(BANK_PATH))
    else:
        for alias, src in (("teacher", "pure_teacher"), ("original_draft", "pure_original_draft")):
            p = BANK_DIR / f"{src}.jsonl.gz"
            if p.exists():
                banks[alias] = [dict(r, bank=alias) for r in read_jsonl(p)]
    for p in sorted(BANK_DIR.glob("*.jsonl.gz")):
        name = p.name[:-len(".jsonl.gz")]
        banks[name] = read_jsonl(p)
    if "exact_spec_original_gamma4" in banks:
        pass
    if BANK_PATH.exists():
        for k in ("teacher", "original_draft"):
            assert verify_prefix_slices(banks[k]), f"provided bank {k}: prefixes are not slices of one response"
    return banks


# ============================================================================== metrics
@torch.inference_mode()
def tail_logits(model, ids: torch.Tensor, start: int) -> torch.Tensor:
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, start:]
    return model.lm_head(h).float()


def _metrics(lp: torch.Tensor, lq: torch.Tensor) -> dict[str, torch.Tensor]:
    p, q = lp.exp(), lq.exp()
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1),
            "tv": 0.5 * (p - q).abs().sum(-1), "acc": torch.minimum(p, q).sum(-1),
            "agree": (p.argmax(-1) == q.argmax(-1)).float()}


def compute_alignment(st: Settings, banks: dict[str, list[dict]], student_names: list[str] | None = None,
                      bank_names: list[str] | None = None) -> pd.DataFrame:
    """Wide dataframe of next-token metrics for every (bank, prompt, position)."""
    dev = get_device()
    tok = load_tokenizer("target")
    ALIGN_DIR.mkdir(parents=True, exist_ok=True)
    student_names = student_names or [n for n in STUDENT_NAMES
                                      if n == "original" or has_weights(student_path(n))]
    teacher = load_lm(TARGET_NAME, dev)
    students = {n: load_lm(student_path(n), dev) for n in student_names}
    V = teacher.config.vocab_size
    for n, m in students.items():
        assert m.config.vocab_size == V, "students and teacher must share the full vocabulary"
    rows, pit_rows = [], []
    for bname in (bank_names or list(banks)):
        groups = group_bank(banks[bname])
        for pid, g in groups.items():
            pids = encode_prompt(tok, g["prompt"])
            L, longest = len(pids), g["longest"]
            m = len(longest)
            ids = torch.tensor([pids + longest], dtype=torch.long, device=dev)
            tl = tail_logits(teacher, ids, L - 1)                   # rows j=0..m predict response token j+1
            lp = torch.log_softmax(tl, -1)
            # ---- PIT of the sampled tokens under the target (distributional-consistency diagnostic)
            if m > 0:
                y = ids[0, L:L + m]
                p = lp[:m].exp()
                gen = torch.Generator().manual_seed(zlib.crc32(f"{bname}:{pid}".encode()))
                u = torch.rand(m, generator=gen).to(dev)
                below = torch.arange(p.shape[-1], device=dev)[None, :] < y[:, None]
                pit = (p * below).sum(-1) + u * p.gather(1, y[:, None])[:, 0]
                nll = -lp[:m].gather(1, y[:, None])[:, 0]
                for j in range(m):
                    pit_rows.append({"bank": bname, "prompt_id": pid, "domain": g["domain"], "response_pos": j + 1,
                                     "pit": float(pit[j]), "target_nll": float(nll[j])})
            sel = torch.tensor([pos - 1 for pos in g["positions"]], device=dev)   # row index = pos-1
            lp_sel = lp[sel]
            ent = -(lp_sel.exp() * lp_sel).sum(-1)
            top3p, top3i = lp_sel.exp().topk(3, -1)
            per = {"bank": bname, "prompt_id": pid, "domain": g["domain"]}
            cols = {"position": g["positions"], "bin": [position_bin(x) for x in g["positions"]],
                    "teacher_entropy": ent.tolist(), "teacher_top3_ids": top3i.tolist(), "teacher_top3_p": top3p.tolist()}
            for sn, sm in students.items():
                lq = torch.log_softmax(tail_logits(sm, ids, L - 1), -1)[sel]
                mt = _metrics(lp_sel, lq)
                for k, v in mt.items():
                    cols[f"{k}__{sn}"] = v.tolist()
                cols[f"argmax__{sn}"] = lq.argmax(-1).tolist()
                cols[f"pT_at_argmax__{sn}"] = lp_sel.exp().gather(1, lq.argmax(-1)[:, None])[:, 0].tolist()
            for i in range(len(g["positions"])):
                r = dict(per)
                r.update({k: v[i] for k, v in cols.items()})
                r["prefix_len"] = g["positions"][i] - 1
                r["prefix_tail_ids"] = longest[max(0, g["positions"][i] - 1 - 24): g["positions"][i] - 1]
                rows.append(r)
        print(f"[align] bank {bname}: done", flush=True)
    df = pd.DataFrame(rows)
    pit = pd.DataFrame(pit_rows)
    df.to_pickle(ALIGN_DIR / "records.pkl")
    pit.to_csv(ALIGN_DIR / "pit_values.csv.gz", index=False)
    del teacher, students
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


# ============================================================================== summaries
METRICS = ("fkl", "rkl", "tv", "acc", "agree")


def long_format(df: pd.DataFrame) -> pd.DataFrame:
    base = ["bank", "prompt_id", "domain", "position", "bin"]
    parts = []
    for sn in sorted({c.split("__")[1] for c in df.columns if c.startswith("fkl__")}):
        d = df[base].copy()
        d["student"] = sn
        for m in METRICS:
            d[m] = df[f"{m}__{sn}"].values
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def summarize(df: pd.DataFrame, out: Path) -> dict:
    lf = long_format(df)
    lf["horizon"] = np.where(lf["bin"] == "65-192", "long(65-192)", "short(1-64)")
    lf["method"] = lf["student"].str.split("_").str[0]
    tabs = {}
    tabs["by_bank_student"] = lf.groupby(["bank", "student"])[list(METRICS)].agg("mean").reset_index()
    tabs["by_bank_student_n"] = lf.groupby(["bank", "student"]).size().reset_index(name="n_tokens")
    tabs["by_bank_student_domain"] = lf.groupby(["bank", "student", "domain"])[list(METRICS)].mean().reset_index()
    tabs["by_bank_student_bin"] = lf.groupby(["bank", "student", "bin"])[list(METRICS)].mean().reset_index()
    tabs["by_bank_student_horizon"] = lf.groupby(["bank", "student", "horizon"])[list(METRICS)].mean().reset_index()
    # method level with training-seed dispersion
    ms = lf[lf["student"] != "original"].copy()
    ms["seed"] = ms["student"].str.split("_").str[1]
    per_seed = ms.groupby(["bank", "method", "seed"])[list(METRICS)].mean().reset_index()
    disp = per_seed.groupby(["bank", "method"])[list(METRICS)].agg(["mean", "std", "min", "max"]).reset_index()
    disp.columns = ["_".join([c for c in col if c]) for col in disp.columns.values]
    tabs["method_seed_dispersion"] = disp
    tabs["per_seed"] = per_seed
    out.mkdir(parents=True, exist_ok=True)
    for k, t in tabs.items():
        t.to_csv(out / f"{k}.csv", index=False)
    return tabs


def bootstrap_alignment(df: pd.DataFrame, bank: str, a: str, b: str, metric: str = "acc", n_boot: int = 2000) -> dict:
    """Paired (same prefixes) bootstrap over prompts of mean metric(a) - mean metric(b)."""
    d = df[df["bank"] == bank]
    pids = sorted(d["prompt_id"].unique())
    g = d.groupby("prompt_id")
    sa = np.array([g.get_group(p)[f"{metric}__{a}"].sum() for p in pids])
    sb = np.array([g.get_group(p)[f"{metric}__{b}"].sum() for p in pids])
    cnt = np.array([len(g.get_group(p)) for p in pids])
    return paired_bootstrap([sa, sb, cnt], lambda x, y, c: (x.sum() - y.sum()) / c.sum(), n_boot=n_boot)


# ============================================================================== consistency checks
def consistency_check(st: Settings, df: pd.DataFrame, out: Path) -> dict:
    """Target-versus-speculative distributional consistency.

    (1) PIT test: if every token of a saved prefix is a draw from the target conditional, its randomised
        probability-integral-transform value is i.i.d. U(0,1).  KS test per bank.  Teacher and exact-speculative
        banks should pass; the original-draft bank (a different law) should fail.
    (2) Alignment of the *original* draft measured on the teacher bank vs the speculative bank
        (same law => equal means up to sampling error), per position bin.
    """
    from scipy import stats
    pit = pd.read_csv(ALIGN_DIR / "pit_values.csv.gz")
    res = {"pit_ks": {}, "alignment_original_draft": {}}
    for b, d in pit.groupby("bank"):
        ks = stats.kstest(d["pit"].values, "uniform")
        res["pit_ks"][b] = {"n_tokens": int(len(d)), "ks_stat": float(ks.statistic), "p_value": float(ks.pvalue),
                            "mean_pit": float(d["pit"].mean()), "mean_target_nll": float(d["target_nll"].mean()),
                            "uniform_not_rejected_at_0.01": bool(ks.pvalue >= 0.01)}
    lf = long_format(df)
    lf = lf[lf["student"] == "original"]
    rng = np.random.default_rng(6304)
    for b in ("teacher", "exact_spec_original_gamma4", "pure_teacher"):
        d = lf[lf["bank"] == b]
        if len(d):
            res["alignment_original_draft"][b] = {m: float(d[m].mean()) for m in METRICS}
            res["alignment_original_draft"][b]["n_tokens"] = int(len(d))
    if "teacher" in res["alignment_original_draft"] and "exact_spec_original_gamma4" in res["alignment_original_draft"]:
        diffs = {}
        for m in METRICS:
            a = lf[lf["bank"] == "exact_spec_original_gamma4"].groupby("prompt_id")[m].agg(["sum", "count"])
            t = lf[lf["bank"] == "teacher"].groupby("prompt_id")[m].agg(["sum", "count"])
            pa, pt = a.index.values, t.index.values
            def stat(ia, it):
                return a["sum"].values[ia].sum() / a["count"].values[ia].sum() - t["sum"].values[it].sum() / t["count"].values[it].sum()
            vals = []
            for _ in range(st.n_boot):
                vals.append(stat(rng.integers(0, len(pa), len(pa)), rng.integers(0, len(pt), len(pt))))
            est = stat(np.arange(len(pa)), np.arange(len(pt)))
            lo, hi = np.percentile(vals, [2.5, 97.5])
            diffs[m] = {"spec_minus_teacher": float(est), "lo": float(lo), "hi": float(hi),
                        "zero_in_ci": bool(lo <= 0 <= hi)}
        res["alignment_original_draft"]["spec_minus_teacher_bootstrap"] = diffs
    save_json(out / "consistency_check.json", res)
    return res


def disagreements(df: pd.DataFrame, tok, out: Path, seed: int = 6304, bank: str = "teacher", k: int = 8) -> str:
    """Aligned prefix-level disagreements between the off- and on-policy student of one seed."""
    a, b = f"off_{seed}", f"on_{seed}"
    if f"tv__{a}" not in df or f"tv__{b}" not in df:
        return ""
    d = df[df["bank"] == bank].copy()
    d["dtv"] = d[f"tv__{a}"] - d[f"tv__{b}"]
    lines = [f"# Prefix-level disagreements (bank `{bank}`, seed {seed}); dtv = TV(off) - TV(on)\n"]
    for title, sub in (("on-policy much closer to teacher", d.nlargest(k, "dtv")),
                       ("off-policy much closer to teacher", d.nsmallest(k, "dtv"))):
        lines.append(f"\n## {title}\n")
        for _, r in sub.iterrows():
            def dec(i): return tok.decode([int(i)]).replace("\n", "\\n")
            t3 = ", ".join(f"{dec(i)!r}:{p:.2f}" for i, p in zip(r["teacher_top3_ids"], r["teacher_top3_p"]))
            lines.append(
                f"- `{r['prompt_id']}` pos {r['position']} ({r['domain']}): ...{tok.decode(r['prefix_tail_ids'])[-80:]!r}\n"
                f"  teacher top3 {t3}\n"
                f"  off argmax {dec(r[f'argmax__{a}'])!r} (pT={r[f'pT_at_argmax__{a}']:.2f}, TV={r[f'tv__{a}']:.2f}) | "
                f"on argmax {dec(r[f'argmax__{b}'])!r} (pT={r[f'pT_at_argmax__{b}']:.2f}, TV={r[f'tv__{b}']:.2f})")
    txt = "\n".join(lines)
    (out / "prefix_disagreements.md").write_text(txt)
    return txt
