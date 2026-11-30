"""Batched ancestral sampling (left padding + explicit attention mask + position ids).

Used for bulk jobs where per-prompt latency does not matter (teacher-response pool, standalone
answer-quality evaluation).  It never applies repetition penalty / top-k / top-p, so the sampling law is
exactly softmax(logits / T), unlike `generate()` which inherits Qwen's generation_config defaults.
"""
from __future__ import annotations

from typing import Sequence

import torch

from .utils import get_device


@torch.inference_mode()
def batched_sample(model, prompts: Sequence[Sequence[int]], cap: int, gen: torch.Generator | None,
                   eos: Sequence[int], pad_id: int, temperature: float = 1.0, greedy: bool = False,
                   device=None) -> list[dict]:
    """Returns per prompt {'tokens': [...incl. EOS if emitted], 'eos': bool}."""
    from transformers import DynamicCache
    dev = device or get_device()
    B = len(prompts)
    L = max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(list(p), dtype=torch.long)
        mask[i, L - len(p):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache()
    eos_t = torch.tensor(list(eos), device=dev, dtype=torch.long)
    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache, use_cache=True,
                logits_to_keep=1)
    logits = out.logits[:, -1].float()
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    cols = []
    last_pos = pos[:, -1:]
    for step in range(cap):
        if greedy:
            x = logits.argmax(-1)
        else:
            x = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=gen)[:, 0]
        x = torch.where(finished, torch.full_like(x, pad_id), x)
        cols.append(x)
        finished = finished | torch.isin(x, eos_t)
        if bool(finished.all()) or step == cap - 1:
            break
        mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=dev)], 1)
        last_pos = last_pos + 1
        out = model(input_ids=x[:, None], attention_mask=mask, position_ids=last_pos, past_key_values=cache,
                    use_cache=True)
        logits = out.logits[:, -1].float()
    toks = torch.stack(cols, 1).tolist()
    eos_set = set(int(e) for e in eos)
    res = []
    for row in toks:
        r, hit = [], False
        for t in row:
            r.append(int(t))
            if t in eos_set:
                hit = True
                break
        res.append({"tokens": r, "eos": hit})
    return res
