"""Exact speculative sampling (Leviathan et al., 2023), written from scratch.

Design
------
* The algorithm works on an abstract *stepper* (a model plus its KV cache) with three operations:
  `forward(tokens) -> logits for every fed token`, `crop(n)` (roll the cache back to n tokens) and
  `length`.  `HFStepper` implements it for Hugging Face causal LMs (DynamicCache); `MarkovStepper`
  (see toy_tests.py) implements it for tiny exactly-solvable models.  The *same* sampler code is
  validated on the toy models (chi-square on the exact joint) and timed on the real models.
* Batch size is 1 per prompt, hence there is no padding in the sampler; this removes a whole class of
  cache-alignment bugs (documented in the README).
* Invariant at the start of every round: the target cache holds seq[:n-1] (everything but the last
  token); the draft cache holds seq[:d] with d <= n-1 (it may lag by one token after a fully accepted
  round, because the draft never consumed its own last proposal).

One round with proposal length g (shortened near the cap so that a round never emits more tokens than
are still allowed):
  1. draft: feed seq[d:], then each sampled proposal; sample x_1..x_g ~ q_j, remembering q_j.
  2. target: ONE forward over [last, x_1..x_g] -> p_1..p_{g+1}  (the single verification pass).
  3. accept x_j with probability min(1, p_j(x_j)/q_j(x_j)); at the first rejection k sample from the
     normalised positive residual [p_k - q_k]_+; if all g are accepted sample the bonus token from p_{g+1}
     (implemented as residual against an all-zero q row, so both cases share one code path).
  4. roll caches back: target to len(seq')-1; draft to min(its length, len(seq')-1).
The target's cache after step 2 contains the keys/values of rejected proposals; step 4 removes them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch

from .utils import get_device, now


# ============================================================================== steppers
class HFStepper:
    """KV-cached incremental forward for a Hugging Face causal LM (batch size 1)."""

    def __init__(self, model, autocast: bool = False):
        self.model = model
        self.autocast = autocast and torch.cuda.is_available()
        self.cache = None
        self.n = 0

    def reset(self) -> None:
        from transformers import DynamicCache
        self.cache = DynamicCache()
        self.n = 0

    @property
    def length(self) -> int:
        return self.n

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, keep_logits: bool = True) -> Optional[torch.Tensor]:
        if ids.dim() == 1:
            ids = ids[None]
        T = ids.shape[1]
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast):
            out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True,
                             logits_to_keep=0 if keep_logits else 1)
        self.cache = out.past_key_values
        self.n += T
        return out.logits[0].float() if keep_logits else None

    def crop(self, n: int) -> None:
        if n < self.n:
            self.cache.crop(n)
            self.n = n


# ============================================================================== results
@dataclass
class GenResult:
    tokens: list
    eos: bool                      # terminated by an EOS token (otherwise by the length cap)
    t_prefill: float = 0.0
    t_decode: float = 0.0
    n_rounds: int = 0              # target verification passes (speculative) / decode steps (target-only)
    proposed: int = 0              # tokens drafted
    examined: int = 0              # proposals on which the acceptance test was actually applied
    accepted: int = 0
    draft_passes: int = 0
    draft_tokens_fed: int = 0
    target_passes: int = 0
    k_hist: list = field(default_factory=list)      # accepted proposals per verification
    g_hist: list = field(default_factory=list)      # proposal length per verification
    phase: dict = field(default_factory=dict)       # summed synchronized phase times (profile mode)
    phase_rounds: list = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def t_total(self) -> float:
        return self.t_prefill + self.t_decode


# ============================================================================== helpers
def _probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    return torch.softmax(logits / temperature, dim=-1)


def _prefill(stepper, prompt: Sequence[int], dev) -> None:
    if len(prompt) > 1:
        stepper.forward(torch.tensor(list(prompt[:-1]), device=dev, dtype=torch.long), keep_logits=False)


# ============================================================================== target-only
def target_only_generate(target, prompt: Sequence[int], max_new: int, gen: torch.Generator,
                         eos: Sequence[int] = (), temperature: float = 1.0, device=None) -> GenResult:
    """Ordinary ancestral sampling with the same stepper / cache code path as the speculative sampler."""
    dev = device or get_device()
    eos_set = set(int(e) for e in eos)
    t0 = now()
    target.reset()
    _prefill(target, prompt, dev)
    t1 = now()
    cur = torch.tensor([prompt[-1]], device=dev, dtype=torch.long)
    out, stop = [], False
    for _ in range(max_new):
        p = _probs(target.forward(cur)[-1], temperature)
        cur = torch.multinomial(p, 1, generator=gen)
        tok = int(cur.item())
        out.append(tok)
        if tok in eos_set:
            stop = True
            break
    t2 = now()
    return GenResult(tokens=out, eos=stop, t_prefill=t1 - t0, t_decode=t2 - t1, n_rounds=len(out),
                     target_passes=len(out))


# ============================================================================== speculative
def speculative_generate(target, draft, prompt: Sequence[int], max_new: int, gamma: int,
                         gen: torch.Generator, eos: Sequence[int] = (), temperature: float = 1.0,
                         profile: bool = False, residual: str = "positive", device=None) -> GenResult:
    """Exact speculative sampling.  `residual='p'` is the deliberately WRONG negative control that
    replaces the positive residual by the target distribution."""
    assert gamma >= 1 and max_new >= 1
    dev = device or get_device()
    eos_set = set(int(e) for e in eos)
    res = GenResult(tokens=[], eos=False)
    t0 = now()
    target.reset()
    draft.reset()
    _prefill(target, prompt, dev)
    _prefill(draft, prompt, dev)
    t1 = now()

    seq = [int(t) for t in prompt]
    out: list[int] = []
    ph = {"draft": 0.0, "verify": 0.0, "accept": 0.0, "rollback": 0.0}
    stop = False
    while len(out) < max_new and not stop:
        r = max_new - len(out)
        g = min(gamma, r - 1)                         # a round emits at most g+1 <= r tokens
        n = len(seq)
        if profile:
            tA = now()
        # ---------------------------------------------------------------- 1. draft proposals
        if g > 0:
            feed = torch.tensor(seq[draft.length:], device=dev, dtype=torch.long)
            res.draft_tokens_fed += int(feed.numel())
            xs_l, qs_l = [], []
            for j in range(g):
                q = _probs(draft.forward(feed)[-1], temperature)
                x = torch.multinomial(q, 1, generator=gen)
                xs_l.append(x)
                qs_l.append(q)
                feed = x
                if j > 0:
                    res.draft_tokens_fed += 1
            xs = torch.cat(xs_l)
            qs = torch.stack(qs_l)
            res.draft_passes += g
            res.proposed += g
        if profile:
            tB = now()
        # ---------------------------------------------------------------- 2. one verification pass
        last = torch.tensor([seq[-1]], device=dev, dtype=torch.long)
        vin = torch.cat([last, xs]) if g > 0 else last
        p = _probs(target.forward(vin), temperature)          # [g+1, V]
        res.target_passes += 1
        if profile:
            tC = now()
        # ---------------------------------------------------------------- 3. accept / residual / bonus
        V = p.shape[-1]
        if g > 0:
            assert qs.shape[-1] == V, "draft/target vocabulary sizes differ"
            ar = torch.arange(g, device=dev)
            ratio = p[:g][ar, xs] / qs[ar, xs]
            u = torch.rand(g, generator=gen, device=dev)
            rej = u >= ratio                                    # accept iff u < min(1, ratio)
            k = torch.where(rej.any(), rej.int().argmax(), torch.full((), g, device=dev, dtype=torch.long))
            qpad = torch.cat([qs, torch.zeros(1, V, device=dev, dtype=qs.dtype)])
        else:
            k = torch.zeros((), device=dev, dtype=torch.long)
            qpad = torch.zeros(1, V, device=dev, dtype=p.dtype)
        kk = k.view(1)
        pk, qk = p.index_select(0, kk)[0], qpad.index_select(0, kk)[0]
        if residual == "positive":
            w = (pk - qk).clamp_min(0)
            w = torch.where(w.sum() > 0, w, pk)                  # p == q exactly: cannot be rejected
        elif residual == "p":
            w = pk                                               # WRONG on purpose (negative control)
        else:
            raise ValueError(residual)
        extra = torch.multinomial(w, 1, generator=gen)
        packed = (torch.cat([xs, extra, kk]) if g > 0 else torch.cat([extra, kk])).tolist()   # one sync
        xs_v, extra_v, k_v = packed[:g], packed[g], packed[g + 1]
        if profile:
            tD = now()
        # ---------------------------------------------------------------- 4. emit + cache rollback
        new = xs_v[:k_v] + [extra_v]
        examined = g if k_v >= g else k_v + 1
        accepted = k_v
        for i, t in enumerate(new):
            if t in eos_set:
                new = new[: i + 1]
                stop = True
                if i < k_v:                  # an *accepted* proposal was EOS: nothing after it is examined
                    examined = accepted = i + 1
                break
        res.examined += examined
        res.accepted += accepted
        if g > 0:
            res.k_hist.append(accepted)
            res.g_hist.append(g)
        seq.extend(new)
        out.extend(new)
        L = len(seq)
        target.crop(L - 1)
        if g > 0:
            draft.crop(L - 1)                 # no-op when the draft is already shorter (fully accepted round)
        res.n_rounds += 1
        if profile:
            tE = now()
            d = (tB - tA, tC - tB, tD - tC, tE - tD)
            for key, v in zip(("draft", "verify", "accept", "rollback"), d):
                ph[key] += v
            res.phase_rounds.append(d)
    t2 = now()
    res.tokens = out
    res.eos = stop
    res.t_prefill = t1 - t0
    res.t_decode = t2 - t1
    res.phase = ph if profile else {}
    return res
