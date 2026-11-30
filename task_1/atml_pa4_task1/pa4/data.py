"""Loaders for the *locked* manifests produced by `scripts/setup_data.py --public`.

Expected files under <data_root>/data/public_locked/:
  c4_calibration_locked.jsonl.gz        128 x 512 tokens  (source_row, token_ids)
  c4_development_locked.jsonl.gz         32 x 512 tokens
  wikitext2_test_windows_locked.jsonl.gz token_ids + score_target_offsets=[1, n+1]
  c4_validation_windows_locked.jsonl.gz  same schema
  hellaswag_val_locked.jsonl.gz          order, source_row_index, example{ctx_a,ctx_b,ctx,endings,label,activity_label,...}
"""
from __future__ import annotations

import gzip
import json
import re
from pathlib import Path


def _read(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Data:
    def __init__(self, data_root, smoke=False):
        root = Path(data_root)
        # accept either the repo root or the data/ folder
        locked = root / "data" / "public_locked"
        if not locked.exists():
            locked = root / "public_locked"
        if not locked.exists():
            raise FileNotFoundError(
                f"{locked} not found. Run `python scripts/setup_data.py --public` inside the data repo first.")
        self.root = root
        self.locked = locked
        self.calib = _read(locked / "c4_calibration_locked.jsonl.gz")
        self.dev = _read(locked / "c4_development_locked.jsonl.gz")
        self.wiki = _read(locked / "wikitext2_test_windows_locked.jsonl.gz")
        self.c4val = _read(locked / "c4_validation_windows_locked.jsonl.gz")
        self.hs = sorted(_read(locked / "hellaswag_val_locked.jsonl.gz"), key=lambda r: r["order"])
        self.revisions = None
        lock = root / "data" / "local_source_revisions.json"
        if lock.exists():
            self.revisions = json.loads(lock.read_text())
        self._check()
        if smoke:   # tiny debugging subset -- results are NOT valid for the assignment
            self.wiki, self.c4val, self.hs = self.wiki[:12], self.c4val[:12], self.hs[:48]
            self.calib, self.dev = self.calib[:128], self.dev[:8]

    def _check(self):
        assert len(self.calib) == 128 and all(len(r["token_ids"]) == 512 for r in self.calib), "calibration manifest"
        assert len(self.dev) == 32 and all(len(r["token_ids"]) == 512 for r in self.dev), "development manifest"
        cal_rows = {r["source_row"] for r in self.calib}
        dev_rows = {r["source_row"] for r in self.dev}
        assert not (cal_rows & dev_rows), "calibration and development rows overlap"
        for name, ws in [("wikitext2", self.wiki), ("c4_val", self.c4val)]:
            n = sum(w["scored_tokens"] for w in ws)
            assert n == 50000, f"{name}: {n} scored tokens (expected 50000)"
            for w in ws:
                lo, hi = w["score_target_offsets"]
                assert lo == 1 and hi == len(w["token_ids"]) and hi - lo == w["scored_tokens"], f"{name}: bad window"
        assert len(self.hs) == 2000, "hellaswag manifest"

    # ------------------------------------------------------------------------------------------
    def calib_ids(self, n=None):
        rows = self.calib if n is None else self.calib[:n]
        return [r["token_ids"] for r in rows]

    def dev_ids(self):
        return [r["token_ids"] for r in self.dev]

    def manifest_summary(self):
        return {
            "calibration_source_rows": [r["source_row"] for r in self.calib],
            "development_source_rows": [r["source_row"] for r in self.dev],
            "wikitext2_windows": len(self.wiki), "wikitext2_scored_tokens": sum(w["scored_tokens"] for w in self.wiki),
            "c4_validation_windows": len(self.c4val), "c4_validation_scored_tokens": sum(w["scored_tokens"] for w in self.c4val),
            "hellaswag_order_ids_first10": [r["order"] for r in self.hs[:10]],
            "source_revisions": self.revisions,
        }


# ---- HellaSwag text preprocessing: identical to lm-evaluation-harness `hellaswag` task ----------
def hs_preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


HS_TASK_INFO = {
    "task": "hellaswag (re-implementation of lm-evaluation-harness convention, task version 1.0, 0-shot)",
    "query": "preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize())",
    "choices": "preprocess(ending); continuation scored as ' ' + choice",
    "acc": "argmax_i loglik_i",
    "acc_norm": "argmax_i loglik_i / len(choice_text in characters)",
    "tokenization": "context/whole encoded with add_special_tokens=False; continuation = whole[len(context_enc):]; trailing context spaces moved to continuation",
}


def hs_build(example: dict):
    ex = example
    ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
    query = hs_preprocess(ex["activity_label"] + ": " + ctx)
    choices = [hs_preprocess(e) for e in ex["endings"]]
    gold = int(ex["label"])
    return query, choices, gold


def hs_encode_pair(tok, context: str, continuation: str):
    """lm-eval `_encode_pair`: keep trailing whitespace of the context with the continuation."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx_enc = tok(context, add_special_tokens=False)["input_ids"]
    cont = whole[len(ctx_enc):]
    return ctx_enc, cont
