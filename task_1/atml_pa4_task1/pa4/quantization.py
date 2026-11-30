"""Group-wise asymmetric weight-only PTQ (Q1), AWQ-style activation-aware scaling (Q2) and its mixed-precision use (Q3).

Quantizer (identical for Q1/Q2/Q3)
  * groups of 128 consecutive INPUT columns of each output row; last group may be shorter (padding by replicating a
    real value of that group => min/max unaffected; padded entries are not stored)
  * s = (wmax - wmin) / (2^b - 1), clamped >= 1e-5, then rounded to FP16 (the stored scale; used for dequantisation)
  * z = clip(round(-wmin / s), 0, 2^b - 1)   (integer zero-point, stored with b bits)
  * q = clip(round(w / s) + z, 0, 2^b - 1);  w_hat = s * (q - z).  round = round-half-to-even (torch.round).
  * no clipping search, no outlier handling.

AWQ-style scaling (what is / is not reproduced)  -- see README for the long version
  REPRODUCED: per-input-channel scale s = xmean^alpha / sqrt(max*min) with xmean = mean |x| over calibration
  tokens; grid search over alpha in {0,.05,...,.95} (AWQ default n_grid=20) minimising the output error of the
  linear layers that share the scaled input; the 4 compatible scale-folding sites of a Llama/Qwen block
  (RMSNorm->qkv, v->o, RMSNorm->gate/up, up->down), including the GQA-aware v->o fold.
  NOT REPRODUCED: AWQ's weight-clipping search (auto_clip), the block-level (full attention / MLP module) search
  objective, searching on all 128x512 tokens (we use a seeded 4096-token subsample), and the packed-kernel inference engine.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch

from . import config as C
from . import storage as ST

_PAD_NOTE = "pad by replicating the last column of the row"


# ---------------------------------------------------------------------------------------------
# Quantizer
# ---------------------------------------------------------------------------------------------
def _grouped(W, g):
    d_out, d_in = W.shape
    pad = (-d_in) % g
    Wf = W.float()
    if pad:
        Wf = torch.cat([Wf, Wf[:, -1:].expand(d_out, pad)], dim=1)
    return Wf.reshape(d_out, -1, g), pad


@torch.no_grad()
def quantize_groups(W, b, g=C.GROUP_SIZE):
    """Return (codes uint8 [d_out,d_in], scales fp32-of-fp16 [d_out,ng], zeros int [d_out,ng])."""
    qmax = float(2 ** b - 1)
    Wg, pad = _grouped(W, g)
    wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((wmax - wmin) / qmax).clamp(min=1e-5).half().float()
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + z, 0, qmax)
    d_out, d_in = W.shape
    codes = q.reshape(d_out, -1)[:, :d_in].to(torch.uint8)
    return codes, s.squeeze(-1), z.squeeze(-1).to(torch.uint8)


@torch.no_grad()
def fake_quant(W, b, g=C.GROUP_SIZE):
    """Quantize-dequantize; returns tensor with W's dtype/device."""
    qmax = float(2 ** b - 1)
    Wg, pad = _grouped(W, g)
    wmin, wmax = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((wmax - wmin) / qmax).clamp(min=1e-5).half().float()
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s) + z, 0, qmax)
    out = ((q - z) * s).reshape(W.shape[0], -1)[:, :W.shape[1]]
    return out.to(W.dtype)


def pack_projection(W, b, g=C.GROUP_SIZE):
    """Real bit-packing of one matrix. Returns (packed dict of numpy arrays, nbytes)."""
    codes, s, z = quantize_groups(W, b, g)
    p = ST.pack_matrix(codes.cpu().numpy(), s.half().cpu().numpy(), z.cpu().numpy(), b)
    return p, ST.packed_nbytes(p)


def verify_packing(W, b, g=C.GROUP_SIZE):
    """Pack, unpack, dequantise with numpy and compare with fake_quant; also compare bytes with the formula."""
    p, nbytes = pack_projection(W, b, g)
    d_out, d_in = W.shape
    codes, s, z = ST.unpack_matrix(p, b, d_out, d_in, g)
    deq = torch.from_numpy(ST.dequant_numpy(codes, s, z, g)).to(W.device)
    ref = fake_quant(W, b, g).float()
    return {"bytes_actual": nbytes, "bytes_formula": ST.packed_bytes_matrix(d_out, d_in, b, g),
            "max_abs_dequant_diff": float((deq - ref).abs().max().item())}


# ---------------------------------------------------------------------------------------------
# AWQ group definitions and folding
# ---------------------------------------------------------------------------------------------
def group_defs(cfg):
    n_h, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.hidden_size // n_h
    return [
        {"name": "attn_in", "members": ["q_proj", "k_proj", "v_proj"], "act": "attn_in", "share": None},
        {"name": "o_in", "members": ["o_proj"], "act": "o_in", "share": (n_kv, n_h // n_kv, hd)},
        {"name": "mlp_in", "members": ["gate_proj", "up_proj"], "act": "mlp_in", "share": None},
        {"name": "down_in", "members": ["down_proj"], "act": "down_in", "share": None},
    ]


def reduce_stat(x, share):
    """Aggregate a per-channel statistic to the folding granularity (GQA: one scale per (kv head, dim))."""
    if share is None:
        return x
    n_kv, rep, hd = share
    return x.view(n_kv, rep, hd).mean(1).reshape(-1)


def expand_scale(s, share):
    if share is None:
        return s
    n_kv, rep, hd = share
    return s.view(n_kv, 1, hd).expand(n_kv, rep, hd).reshape(-1)


def scale_from_stat(xmean, alpha, eps=C.AWQ_X_EPS):
    s = xmean.float().pow(alpha).clamp(min=eps)
    return s / (s.max() * s.min()).sqrt()


@torch.no_grad()
def awq_search(Ws, bits, X, xmean, share=None, grid=C.AWQ_GRID):
    """Grid-search the shared per-channel scale for linears `Ws` (list of fp16 [d_out_k, d_in]) quantised at `bits`.

    X: dense calibration inputs [T, d_in] fp16 on GPU; xmean: mean|x| per input channel (float32, length d_in).
    Returns dict(best_alpha, s (folding granularity), s_full (per input channel), rel_err[list], err_curve).
    alpha = 0 reproduces plain Q1 (s == 1), so the searched error can never exceed Q1's on the search tokens.
    """
    X = X.to(Ws[0].device)
    ref = [(X @ W.t()).float() for W in Ws]
    ref_energy = [r.pow(2).sum().item() for r in ref]
    xm = reduce_stat(xmean.to(Ws[0].device).float(), share)
    best = None
    curve = []
    for alpha in grid:
        s = scale_from_stat(xm, alpha)
        sf = expand_scale(s, share)
        errs = []
        for W, b, r in zip(Ws, bits, ref):
            Wsc = (W.float() * sf[None, :]).half()                    # the folded weight as it would be stored
            What = (fake_quant(Wsc, b).float() / sf[None, :]).half()  # effective (unfolded) weight
            errs.append((X @ What.t()).float().sub(r).pow(2).sum().item())
        tot = sum(errs)
        curve.append(tot)
        if best is None or tot < best["tot"]:
            best = {"tot": tot, "alpha": alpha, "s": s, "s_full": sf, "errs": errs}
    return {"best_alpha": best["alpha"], "s": best["s"], "s_full": best["s_full"],
            "rel_err": [e / max(en, 1e-30) for e, en in zip(best["errs"], ref_energy)],
            "rel_err_alpha0": None, "err_curve": curve}


@torch.no_grad()
def fold_scales_(layer, sc):
    """Apply inverse-compensated scales to a decoder layer in place (works for any dtype).

    sc keys: attn_in [d], o_kv [n_kv*hd] and o_full [d], mlp_in [d], down_in [d_ff]
      RMSNorm1 weight /= s_attn ;  q,k,v columns *= s_attn
      v_proj rows (and bias) /= s_o_kv ; o_proj columns *= s_o_full      (GQA-consistent)
      RMSNorm2 weight /= s_mlp ;  gate,up columns *= s_mlp
      up_proj rows /= s_down ;  down_proj columns *= s_down
    """
    def mul_cols(lin, s):
        lin.weight.copy_((lin.weight.float() * s.float()[None, :]).to(lin.weight.dtype))

    def div_rows(lin, s):
        lin.weight.copy_((lin.weight.float() / s.float()[:, None]).to(lin.weight.dtype))

    a = layer.self_attn
    s = sc["attn_in"]
    layer.input_layernorm.weight.copy_((layer.input_layernorm.weight.float() / s.float()).to(layer.input_layernorm.weight.dtype))
    for lin in (a.q_proj, a.k_proj, a.v_proj):
        mul_cols(lin, s)
    div_rows(a.v_proj, sc["o_kv"])
    if a.v_proj.bias is not None:
        a.v_proj.bias.copy_((a.v_proj.bias.float() / sc["o_kv"].float()).to(a.v_proj.bias.dtype))
    mul_cols(a.o_proj, sc["o_full"])
    m = layer.mlp
    s = sc["mlp_in"]
    layer.post_attention_layernorm.weight.copy_((layer.post_attention_layernorm.weight.float() / s.float()).to(layer.post_attention_layernorm.weight.dtype))
    for lin in (m.gate_proj, m.up_proj):
        mul_cols(lin, s)
    div_rows(m.up_proj, sc["down_in"])
    mul_cols(m.down_proj, sc["down_in"])


@torch.no_grad()
def verify_fold(model, block_idx=0, seed=0, T=64):
    """FP32 check that folding random positive scales (no rounding) leaves the block output unchanged."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = next(model.parameters()).device
    layer = copy.deepcopy(model.model.layers[block_idx]).float().to(dev)
    cfg = model.config
    d, dff = cfg.hidden_size, cfg.intermediate_size
    n_kv = cfg.num_key_value_heads
    hd = d // cfg.num_attention_heads
    share = (n_kv, cfg.num_attention_heads // n_kv, hd)
    rnd = lambda n: torch.exp(0.5 * torch.randn(n, generator=g)).to(dev)
    s_kv = rnd(n_kv * hd)
    sc = {"attn_in": rnd(d), "o_kv": s_kv, "o_full": expand_scale(s_kv, share), "mlp_in": rnd(d), "down_in": rnd(dff)}
    h = (torch.randn(1, T, d, generator=g) * 2.0).to(dev)
    pos = torch.arange(T, device=dev)[None]
    pe = model.model.rotary_emb(h, pos)

    def run(l):
        o = l(h, attention_mask=None, position_ids=pos, position_embeddings=pe)
        return o[0] if isinstance(o, tuple) else o

    y0 = run(layer)
    fold_scales_(layer, sc)
    y1 = run(layer)
    return float(((y1 - y0).norm() / y0.norm()).item())


# ---------------------------------------------------------------------------------------------
# Whole-model quantization
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def quantize_model_(model, bits_of, use_awq, act_dir, stats, progress=None):
    """Quantise every eligible projection in place.

    bits_of(i, name) -> b.   use_awq: search+fold scales first (Q2/Q3) or plain RTN (Q1).
    act_dir: folder with per-block cached dense inputs (see calibration.py).  stats: calibration stats dict.
    Returns per-projection report {uid: {bits, rel_err, alpha}} (rel_err on cached dense calibration activations;
    for Q1 it is computed with s = 1 so Q1/Q2 numbers are directly comparable).
    """
    from .modeling import uid, get_proj
    cfg = model.config
    groups = group_defs(cfg)
    report = {}
    for i, layer in enumerate(model.model.layers):
        acts = torch.load(f"{act_dir}/acts_block{i:02d}.pt", map_location="cuda")
        sc = {}
        for gd in groups:
            mem = [get_proj(model, i, n) for n in gd["members"]]
            Ws = [m.weight for m in mem]
            bs = [bits_of(i, n) for n in gd["members"]]
            xmean = stats[uid(i, gd["members"][0])]["abs_mean"]
            if use_awq:
                res = awq_search(Ws, bs, acts[gd["act"]], xmean, gd["share"])
                alpha, errs = res["best_alpha"], res["rel_err"]
                s = res["s"]
            else:
                alpha, s = 0.0, None
                X = acts[gd["act"]].to(Ws[0].device)
                errs = []
                for W, b in zip(Ws, bs):
                    What = fake_quant(W, b)
                    y = (X @ W.t()).float()
                    errs.append(float(((X @ What.t()).float() - y).pow(2).sum().item() / y.pow(2).sum().item()))
            for n, b, e in zip(gd["members"], bs, errs):
                report[uid(i, n)] = {"bits": b, "rel_err": e, "alpha": alpha}
            if use_awq:
                if gd["name"] == "attn_in":
                    sc["attn_in"] = s
                elif gd["name"] == "o_in":
                    sc["o_kv"], sc["o_full"] = s, expand_scale(s, gd["share"])
                elif gd["name"] == "mlp_in":
                    sc["mlp_in"] = s
                else:
                    sc["down_in"] = s
        if use_awq:
            fold_scales_(layer, sc)
        for n in C.PROJ_NAMES:
            lin = get_proj(model, i, n)
            lin.weight.copy_(fake_quant(lin.weight, bits_of(i, n)))
        del acts
        if progress and (i + 1) % 7 == 0:
            progress(f"quantized blocks {i + 1}/{len(model.model.layers)}")
    return report
