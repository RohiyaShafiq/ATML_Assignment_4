"""Perplexity (per-window NLL, for window-level bootstrap) and zero-shot HellaSwag scoring."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from .data import hs_build, hs_encode_pair


@torch.inference_mode()
def window_nll(model, seqs, offsets=None, batch=C.PPL_BATCH, pad_id=0):
    """Per-sequence summed NLL and scored-token counts.

    seqs: list[list[int]] -- each sequence is evaluated independently (no state carried across sequences).
    offsets: list[(lo, hi)] -- target positions lo..hi-1 are scored (token at position t is predicted from <t).
             Default (1, len): the first token of every sequence is never scored.
    Right padding is harmless under causal attention (padded positions are never attended by real tokens).
    """
    dev = next(model.parameters()).device
    n = len(seqs)
    if offsets is None:
        offsets = [(1, len(s)) for s in seqs]
    order = sorted(range(n), key=lambda i: -len(seqs[i]))
    nll = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.int64)
    for b0 in range(0, n, batch):
        idx = order[b0:b0 + batch]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
        ids = ids.to(dev)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        for r, i in enumerate(idx):
            lo, hi = offsets[i]
            logits = model.lm_head(hidden[r, lo - 1:hi - 1]).float()
            tgt = ids[r, lo:hi]
            nll[i] = F.cross_entropy(logits, tgt, reduction="sum").item()
            cnt[i] = hi - lo
    return nll, cnt


def ppl_from(nll, cnt):
    N = int(cnt.sum())
    mean = float(nll.sum() / N)
    return {"N": N, "mean_nll": mean, "ppl": math.exp(mean)}


def eval_windows(model, windows, batch=C.PPL_BATCH):
    seqs = [w["token_ids"] for w in windows]
    offs = [tuple(w["score_target_offsets"]) for w in windows]
    return window_nll(model, seqs, offs, batch)


def mean_nll_ids(model, id_lists, batch=C.PPL_BATCH):
    nll, cnt = window_nll(model, id_lists, None, batch)
    return float(nll.sum() / cnt.sum())


# ---- HellaSwag --------------------------------------------------------------------------------
class HellaSwag:
    """Builds all (context, continuation) token pairs once; scores them for any model."""

    def __init__(self, tok, records):
        self.items = []     # per example
        self.reqs = []      # (ex_idx, choice_idx, ctx_ids, cont_ids)
        for ei, r in enumerate(records):
            query, choices, gold = hs_build(r["example"])
            self.items.append({"order": r["order"], "source_row_index": r["source_row_index"],
                               "query": query, "choices": choices, "gold": gold,
                               "char_len": [float(len(c)) for c in choices]})
            for ci, ch in enumerate(choices):
                ctx_ids, cont_ids = hs_encode_pair(tok, query, " " + ch)
                self.reqs.append((ei, ci, ctx_ids, cont_ids))
        self.n = len(records)
        self.gold = np.array([it["gold"] for it in self.items])
        self.char_len = np.array([it["char_len"] for it in self.items])

    @torch.inference_mode()
    def score(self, model, n_examples=None, batch=C.HS_BATCH):
        n_ex = self.n if n_examples is None else n_examples
        reqs = [r for r in self.reqs if r[0] < n_ex]
        dev = next(model.parameters()).device
        order = sorted(range(len(reqs)), key=lambda i: -(len(reqs[i][2]) + len(reqs[i][3])))
        ll = np.zeros((n_ex, 4), dtype=np.float64)
        for b0 in range(0, len(order), batch):
            idx = order[b0:b0 + batch]
            seqs = [reqs[i][2] + reqs[i][3] for i in idx]
            L = max(len(s) for s in seqs)
            ids = torch.zeros((len(idx), L), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, :len(s)] = torch.tensor(s)
            ids = ids.to(dev)
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            for r, i in enumerate(idx):
                ei, ci, cx, ct = reqs[i]
                lo, hi = len(cx), len(cx) + len(ct)
                logits = model.lm_head(hidden[r, lo - 1:hi - 1]).float()
                lp = torch.log_softmax(logits, dim=-1)
                tgt = torch.tensor(ct, device=dev)
                ll[ei, ci] = lp.gather(1, tgt[:, None]).sum().item()
        return ll

    def metrics(self, ll):
        n = ll.shape[0]
        gold = self.gold[:n]
        acc = float((ll.argmax(1) == gold).mean())
        acc_norm = float(((ll / self.char_len[:n]).argmax(1) == gold).mean())
        return {"n": n, "acc": acc, "acc_norm": acc_norm}


# ---- qualitative continuation ------------------------------------------------------------------
@torch.inference_mode()
def greedy_continuations(model, tok, prompts_ids, new_tokens=48):
    dev = next(model.parameters()).device
    outs = []
    for ids in prompts_ids:
        x = torch.tensor([ids], device=dev)
        y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=new_tokens, do_sample=False,
                           pad_token_id=tok.eos_token_id)
        outs.append(tok.decode(y[0, len(ids):], skip_special_tokens=True))
    return outs


def evaluate(model, tok, data, hs: HellaSwag, hs_n: int, ppl_batch=C.PPL_BATCH):
    """Full evaluation of one model state. Returns (metrics dict, raw arrays dict)."""
    w_nll, w_cnt = eval_windows(model, data.wiki, ppl_batch)
    c_nll, c_cnt = eval_windows(model, data.c4val, ppl_batch)
    ll = hs.score(model, hs_n)
    m = {"wikitext2": ppl_from(w_nll, w_cnt), "c4_val": ppl_from(c_nll, c_cnt),
         "hellaswag": hs.metrics(ll)}
    # first-512 diagnostic subset is always available as a view of the same scores
    m["hellaswag_diag512"] = hs.metrics(ll[:C.HELLASWAG_DIAG])
    raw = {"wiki_nll": w_nll, "wiki_cnt": w_cnt, "c4_nll": c_nll, "c4_cnt": c_cnt, "hs_ll": ll}
    return m, raw
