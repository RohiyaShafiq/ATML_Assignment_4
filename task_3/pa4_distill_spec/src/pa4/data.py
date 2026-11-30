"""Data access: GSM8K / short-form prompts, deterministic training schedules, prefix banks."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from .config import DATA_REPO, Settings
from .utils import read_jsonl

LOCKED = DATA_REPO / "data" / "public_locked"
BANK_PATH = DATA_REPO / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
SHORT_DIR = DATA_REPO / "data" / "short_form"


@dataclass
class Prompt:
    pid: str
    text: str
    domain: str          # math | short_familiar | short_shifted | short_train
    gold: str
    family: Optional[int] = None

    @property
    def category(self) -> str:       # quota category
        return "math" if self.domain == "math" else "short"


def gsm8k_gold(answer_text: str) -> str:
    return answer_text.split("####")[-1].strip().replace(",", "").replace("$", "")


def load_gsm8k(split: str) -> list[Prompt]:
    rows = read_jsonl(LOCKED / f"gsm8k_{split}_locked.jsonl.gz")
    rows.sort(key=lambda r: r["order"])
    tag = "GSM8K" if split == "test" else "GSM8K-train"
    out = []
    for r in rows:
        ex = r["example"]
        out.append(Prompt(pid=f"{tag}-{r['order']:04d}", text=ex["question"], domain="math",
                          gold=gsm8k_gold(ex["answer"])))
    return out


def load_short(split: str) -> list[Prompt]:
    rows = read_jsonl(SHORT_DIR / f"short_{split}.jsonl")
    out = []
    for r in rows:
        if split == "train":
            dom = "short_train"
        else:
            dom = "short_familiar" if r["split"] == "familiar" else "short_shifted"
        out.append(Prompt(pid=r["id"], text=r["input"], domain=dom, gold=r["answer"], family=r["family"]))
    return out


def test_prompts(st: Settings) -> list[Prompt]:
    """The 120 held-out prompts (60 GSM8K + 30 familiar + 30 shifted short-form), in fixed order.
    In quick mode a prefix of each group is taken."""
    math = load_gsm8k("test")[: st.n_test_math]
    short = load_short("test")
    fam = [p for p in short if p.domain == "short_familiar"][: st.n_test_short // 2]
    shf = [p for p in short if p.domain == "short_shifted"][: st.n_test_short // 2]
    return math + fam + shf


def train_pools() -> dict[str, list[Prompt]]:
    return {"math": load_gsm8k("train"), "short": load_short("train")}


# ----------------------------------------------------------------------------- schedules
def category_permutation(seed: int, category: str, n: int) -> list[int]:
    """Fixed, seeded permutation used for round-robin selection within a quota category."""
    idx = list(range(n))
    random.Random(f"PA4-sched:{seed}:{category}").shuffle(idx)
    return idx


class Schedule:
    """Deterministic prompt schedule shared by both methods.

    presentation k of category c -> prompt perm[c][k mod n_c]   (round-robin, reused after exhaustion)
    Categories are interleaved so that the fraction of each quota consumed stays balanced
    (the category with the smaller consumed fraction goes next; ties -> math).
    """

    def __init__(self, seed: int, pools: dict[str, list[Prompt]], st: Settings):
        self.pools = pools
        self.perm = {c: category_permutation(seed, c, len(pools[c])) for c in pools}
        self.quota = {"math": st.quota_math, "short": st.quota_short}
        self.count = {"math": 0, "short": 0}           # presentations issued so far per category

    def prompt_at(self, cat: str, k: int) -> Prompt:
        p = self.perm[cat]
        return self.pools[cat][p[k % len(p)]]

    @staticmethod
    def next_category(scored: dict, quota: dict) -> Optional[str]:
        rem = {c: quota[c] - scored[c] for c in quota}
        open_ = [c for c in ("math", "short") if rem[c] > 0]
        if not open_:
            return None
        return min(open_, key=lambda c: (scored[c] / quota[c], 0 if c == "math" else 1))

    def take(self, cat: str) -> tuple[int, Prompt]:
        k = self.count[cat]
        self.count[cat] += 1
        return k, self.prompt_at(cat, k)


# ----------------------------------------------------------------------------- prompts -> ids
def encode_prompt(tok, text: str) -> list[int]:
    """Single user turn rendered with the model's chat template (default Qwen system prompt),
    generation prompt appended.  Identical for every method / model / condition."""
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                add_generation_prompt=True)
    return list(tok(s, add_special_tokens=False)["input_ids"])


# ----------------------------------------------------------------------------- prefix banks
def domain_of(pid: str) -> str:
    if pid.startswith("GSM8K"):
        return "math"
    if "familiar" in pid:
        return "short_familiar"
    if "shifted" in pid:
        return "short_shifted"
    return "short_train"


def position_bin(pos: int) -> str:
    if pos <= 16:
        return "1-16"
    if pos <= 32:
        return "17-32"
    if pos <= 64:
        return "33-64"
    return "65-192"


def select_positions(seq_len: int, pid: str, which: str, st: Settings, ref_seed: int = 6304) -> list[int]:
    """Identical rule to scripts/setup_data.py: stratified positions, seeded by (prompt, bank)."""
    rng = random.Random(f"PA4-banks-v1:{ref_seed}:{pid}:{which}")
    positions = []
    for lo, hi, n in st.bank_bins:
        cand = list(range(lo, min(hi, seq_len) + 1))
        positions.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return positions


def load_banks(path=BANK_PATH) -> dict[str, list[dict]]:
    """bank name -> list of records (prompt_id, position, prompt, response_prefix_token_ids, ...)."""
    banks: dict[str, list[dict]] = defaultdict(list)
    for r in read_jsonl(path):
        banks[r["bank"]].append(r)
    return dict(banks)


def group_bank(records: list[dict]) -> dict[str, dict]:
    """Group a bank's records by prompt.  Each group stores the longest saved prefix; all other
    prefixes of that prompt must be prefixes of it (they are slices of one sampled response).
    Returns pid -> {prompt, domain, longest(list), positions(list of (pos, prefix_len))}."""
    groups: dict[str, dict] = {}
    for r in records:
        g = groups.setdefault(r["prompt_id"], {"prompt": r["prompt"], "domain": domain_of(r["prompt_id"]),
                                               "longest": [], "positions": [], "meta": {}})
        ids = r["response_prefix_token_ids"]
        pos = int(r["position"])
        assert len(ids) == pos - 1, "prefix length must equal position-1"
        if len(ids) > len(g["longest"]):
            g["longest"] = ids
        g["positions"].append(pos)
        for k in ("producing_checkpoint", "source_length"):
            if k in r:
                g["meta"][k] = r[k]
    for pid, g in groups.items():
        g["positions"] = sorted(set(g["positions"]))
        # consistency: every saved prefix is a slice of the longest prefix (verified by prefix lengths
        # only when records are present; the provided banks store slices of one response).
    return groups


def verify_prefix_slices(records: list[dict]) -> bool:
    by = defaultdict(list)
    for r in records:
        by[r["prompt_id"]].append(r["response_prefix_token_ids"])
    for pid, lst in by.items():
        lst.sort(key=len)
        for a, b in zip(lst, lst[1:]):
            if b[: len(a)] != a:
                return False
    return True


# ----------------------------------------------------------------------------- answer extraction
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _norm_num(s: str) -> Optional[str]:
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return str(int(v)) if abs(v - round(v)) < 1e-9 else str(v)


def extract_math_answer(text: str) -> Optional[str]:
    """\\boxed{...} > 'answer is X' > last number.  Returns normalised number string or None."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        m = _NUM.findall(boxed[-1])
        if m:
            return _norm_num(m[-1])
    m = re.findall(r"answer\s*(?:is|:)\s*\$?\s*(-?\d[\d,]*\.?\d*)", text, flags=re.I)
    if m:
        return _norm_num(m[-1])
    m = _NUM.findall(text)
    if m:
        return _norm_num(m[-1])
    return None


def short_norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def score_short(response: str, gold: str) -> dict:
    r, g = short_norm(response), short_norm(gold)
    exact = (r == g)
    contains = bool(g) and (re.search(rf"(?<!\w){re.escape(g)}(?!\w)", r) is not None)
    return {"exact": exact, "contains": contains, "n_words": len(r.split())}
