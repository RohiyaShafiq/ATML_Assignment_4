"""Part C core: prompt encoding, post-prefill KV-cache editing (eviction / quantisation / hybrid), greedy decoding.

Cache convention (HF DynamicCache): keys are stored POST-RoPE, so a retained key keeps its original absolute rotation.
After editing we decode with explicit position_ids = original absolute positions and cache_position = physical length,
so retained tokens are never renumbered.  The last prompt token is NOT prefilled: it is fed through the edited cache so the
first generated token already sees the compressed context.  Newly generated tokens stay FP16.
"""
from __future__ import annotations
import re
import torch, torch.nn.functional as F
from transformers import DynamicCache
from . import kvq

METHODS = ("full_fp16", "evict_sink_recent", "evict_question_aware", "int4_token", "int4_k_channel", "hybrid_fp16_int2")


# ---------------------------------------------------------------- prompt
def encode_case(tok, case, device):
    msgs = [{"role": "user", "content": case["user_text"]}]
    full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    base = full.index(case["user_text"])
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    q_char = base + case["user_text"].index("QUESTION_BEGIN")
    e0, e1 = base + case["evidence_char_start"], base + case["evidence_char_end"]
    q_tok = next(i for i, (a, b) in enumerate(offs) if a >= q_char or b > q_char)
    ev = [i for i, (a, b) in enumerate(offs) if b > e0 and a < e1]
    return {"ids": torch.tensor([ids], device=device), "q_tok": q_tok, "evidence": ev, "n": len(ids)}


# ---------------------------------------------------------------- prefill + question-window attention scores
@torch.no_grad()
def prefill(model, ids_ctx, obs_start):
    """Run ids_ctx (all but last prompt token).  Returns DynamicCache and per-layer obs queries (post-RoPE)."""
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    layers = model.model.layers; cfg = model.config
    nh, dh = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    n = ids_ctx.shape[1]; obs = {}; hooks = []
    for li, layer in enumerate(layers):
        def hook(mod, inp, out, li=li):
            obs[li] = out[:, obs_start:].detach()
        hooks.append(layer.self_attn.q_proj.register_forward_hook(hook))
    cache = DynamicCache()
    try:
        out = model(ids_ctx, past_key_values=cache, use_cache=True)
    finally:
        for h in hooks: h.remove()
    pos = torch.arange(obs_start, n, device=ids_ctx.device)[None]
    cos, sin = model.model.rotary_emb(obs[0], pos)
    qs = {}
    for li, q in obs.items():
        q = q.view(1, -1, nh, dh).transpose(1, 2)                         # [1,nh,w,dh]
        qs[li] = apply_rotary_pos_emb(q, q, cos, sin)[0]
    return cache, qs, out


@torch.no_grad()
def token_scores(cache, qs, obs_start, pool=7):
    """SnapKV-style importance per layer: mean (over heads and observation queries) attention onto each context token,
    then 1-D average pooling.  Returns {layer: [n] float}."""
    sc = {}
    for li, q in qs.items():
        K = cache.layers[li].keys[0]                                       # [kvh,n,dh]
        kvh, n, dh = K.shape; nh = q.shape[1]; w = q.shape[2]
        Kr = K.repeat_interleave(nh // kvh, 0)                            # [nh,n,dh]
        lg = torch.einsum("hwd,hnd->hwn", q[0].float(), Kr.float()) / dh ** 0.5
        qpos = torch.arange(obs_start, obs_start + w, device=K.device)[:, None]
        lg = lg.masked_fill(torch.arange(n, device=K.device)[None, None, :] > qpos[None], float("-inf"))
        a = torch.softmax(lg, -1).mean((0, 1))
        sc[li] = F.avg_pool1d(a[None, None], pool, 1, pool // 2, count_include_pad=False)[0, 0]
    return sc


# ---------------------------------------------------------------- policies -> indices to keep (per layer, same count)
def idx_sink_recent(n, keep, sink, device):
    sink = min(sink, keep); r = keep - sink
    return torch.cat([torch.arange(sink, device=device), torch.arange(n - r, n, device=device)])


def idx_question_aware(score, n, keep, sink, recent, obs_start):
    dev = score.device; fixed = torch.zeros(n, dtype=torch.bool, device=dev)
    fixed[:min(sink, keep)] = True
    rec = min(recent, keep - int(fixed.sum())); 
    if rec > 0: fixed[n - rec:] = True
    room = keep - int(fixed.sum())
    if room > 0:
        s = score.clone().float(); s[fixed] = -1.0
        fixed[torch.topk(s, room).indices] = True
    return fixed.nonzero().flatten()


def gather_keep(cache, idx_per_layer):
    new = DynamicCache()
    for li, idx in enumerate(idx_per_layer):
        L = cache.layers[li]; new.update(L.keys[:, :, idx].contiguous(), L.values[:, :, idx].contiguous(), li)
    return new


def clone(cache):
    new = DynamicCache()
    for li, L in enumerate(cache.layers): new.update(L.keys.clone(), L.values.clone(), li)
    return new


def quantise_cache(cache, mode, group=64):
    """Fake-quant in place. mode: int4_token | int4_k_channel.  Returns FP16-equivalent byte count of the quantised store."""
    total = 0.0
    for L in cache.layers:
        K, V = L.keys, L.values; n = K.shape[2]
        if mode == "int4_token":
            L.keys, L.values = kvq.fake_quant(K, -1, group, 4), kvq.fake_quant(V, -1, group, 4)
            total += kvq.packed_bytes(K.numel(), 4, group) + kvq.packed_bytes(V.numel(), 4, group)
        elif mode == "int4_k_channel":
            m = (n // group) * group                                        # full 64-token blocks quantised; tail stays FP16
            Kq = K.clone()
            if m: Kq[:, :, :m] = kvq.fake_quant(K[:, :, :m], 2, group, 4)
            L.keys, L.values = Kq, kvq.fake_quant(V, -1, group, 4)
            total += kvq.packed_bytes(K[:, :, :m].numel(), 4, group) + kvq.fp16_bytes(K[:, :, m:].numel()) + kvq.packed_bytes(V.numel(), 4, group)
        else: raise ValueError(mode)
    return total


def hybrid_cache(cache, scores, n, obs_start, sink, recent, group=64, lo_bits=2):
    """Top fraction `a` (solved so bytes == INT4 budget) kept FP16 (sink + recent + highest question-attention);
    every other token INT2 token-wise (group 64).  No token is dropped.  Returns bytes."""
    a = kvq.hybrid_fp16_fraction(group, lo_bits=lo_bits); n_hi = int(a * n)
    total = 0.0; kept_hi = []
    for li, L in enumerate(cache.layers):
        hi = idx_question_aware(scores[li], n, n_hi, sink, recent, obs_start)
        mask = torch.zeros(n, dtype=torch.bool, device=L.keys.device); mask[hi] = True
        m = mask[None, None, :, None]
        L.keys = torch.where(m, L.keys, kvq.fake_quant(L.keys, -1, group, lo_bits))
        L.values = torch.where(m, L.values, kvq.fake_quant(L.values, -1, group, lo_bits))
        numel = L.keys.shape[1] * L.keys.shape[3]
        total += 2 * (n_hi * numel * 2 + (n - n_hi) * kvq.packed_bytes(numel, lo_bits, group))
        kept_hi.append(hi)
    return total, kept_hi


# ---------------------------------------------------------------- decode
@torch.no_grad()
def greedy_decode(model, cache, last_id, n_prompt, max_new, eos_ids):
    """cache holds a (possibly edited) context of physical length cache.get_seq_length(); absolute position of next token = n_prompt-1."""
    out = []; cur = last_id; dev = last_id.device
    for i in range(max_new):
        phys = cache.get_seq_length()
        logits = model(cur, past_key_values=cache, use_cache=True, position_ids=torch.tensor([[n_prompt - 1 + i]], device=dev),
                       cache_position=torch.tensor([phys], device=dev)).logits[:, -1]
        nxt = logits.argmax(-1, keepdim=True)
        t = int(nxt)
        if t in eos_ids: break
        out.append(t); cur = nxt
    return out


def parse_code(text):
    m = re.search(r"\d{5}", text)
    return m.group(0) if m else None


def eos_ids_for(tok):
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id: ids.add(i)
    return {i for i in ids if i is not None}


def run_prompt(model, tok, case, methods, st, eos):
    """All methods for one case.  Returns list of result dicts."""
    dev = next(model.parameters()).device
    enc = encode_case(tok, case, dev); ids, n, q_tok = enc["ids"], enc["n"], enc["q_tok"]
    ctx = ids[:, :-1]; nctx = n - 1; last = ids[:, -1:]
    cache0, qs, _ = prefill(model, ctx, q_tok)
    scores = token_scores(cache0, qs, q_tok)
    ev = torch.tensor(enc["evidence"], device=dev)
    kvh, dh = cache0.layers[0].keys.shape[1], cache0.layers[0].keys.shape[3]; nl = len(cache0.layers)
    fp16_total = 2 * nl * nctx * kvh * dh * 2.0
    budget = nl * 2 * kvq.packed_bytes(nctx * kvh * dh, 4, st.C_group)
    keep = int(budget // (2 * nl * kvh * dh * 2.0))                        # tokens affordable in FP16 at the INT4 byte budget
    res = []
    for m in methods:
        c = clone(cache0)
        ev_ret = 1.0; nbytes = fp16_total; kept = nctx
        if m == "evict_sink_recent":
            idx = idx_sink_recent(nctx, keep, st.C_sink, dev); c = gather_keep(cache0, [idx] * nl)
            nbytes = 2 * nl * keep * kvh * dh * 2.0; kept = keep; ev_ret = float(torch.isin(ev, idx).float().mean())
        elif m == "evict_question_aware":
            idxs = [idx_question_aware(scores[l], nctx, keep, st.C_sink, st.C_recent, q_tok) for l in range(nl)]
            c = gather_keep(cache0, idxs); nbytes = 2 * nl * keep * kvh * dh * 2.0; kept = keep
            ev_ret = float(torch.stack([torch.isin(ev, i).float().mean() for i in idxs]).mean())
        elif m in ("int4_token", "int4_k_channel"):
            nbytes = quantise_cache(c, m, st.C_group)
        elif m == "hybrid_fp16_int2":
            nbytes, hi = hybrid_cache(c, scores, nctx, q_tok, st.C_sink, st.C_recent, st.C_group)
            ev_ret = float(torch.stack([torch.isin(ev, i).float().mean() for i in hi]).mean())   # fraction kept at FP16
        toks = greedy_decode(model, c, last, n, st.C_max_new, eos)
        text = tok.decode(toks, skip_special_tokens=True)
        pred = parse_code(text)
        res.append({"id": case["id"], "method": m, "pred": pred, "gold": case["code"], "correct": int(pred == case["code"]),
                    "text": text, "n_prompt": n, "kept_tokens": kept, "kv_bytes": nbytes, "kv_bytes_fp16": fp16_total,
                    "budget_bytes": budget, "evidence_fp16_retention": ev_ret, "target_tokens": case["target_tokens"],
                    "position": case["position"], "distractors": case["distractors"]})
        del c
    return res
