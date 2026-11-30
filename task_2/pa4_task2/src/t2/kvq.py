"""Group-wise asymmetric low-bit quantisation of KV tensors + real bit packing + byte accounting.

x: [..., ] any tensor; `dim` = axis along which groups of `group` consecutive elements share (scale, zero).
scale and zero (=group min) are stored in FP16 (4 bytes / group) and the dequantiser uses the FP16-rounded values,
so fake-quant (quant->dequant) is bit-identical to unpack(pack(.)).
"""
from __future__ import annotations
import torch


def _to_groups(x, dim, group):
    x = x.movedim(dim, -1)
    n = x.shape[-1]
    assert n % group == 0, f"axis length {n} not a multiple of group {group}"
    return x.reshape(*x.shape[:-1], n // group, group)


def quantize(x, dim=-1, group=64, bits=4):
    """returns (codes uint8 [...,ng,group], scale fp16 [...,ng], zero fp16 [...,ng], meta)"""
    g = _to_groups(x.float(), dim, group)
    lo, hi = g.amin(-1), g.amax(-1)
    lo16 = lo.half(); lvl = 2 ** bits - 1
    scale = ((hi - lo16.float()) / lvl).clamp_min(1e-8).half()
    codes = torch.round((g - lo16.float()[..., None]) / scale.float()[..., None]).clamp_(0, lvl).to(torch.uint8)
    return codes, scale, lo16, {"dim": dim % x.ndim, "shape": tuple(x.shape), "dtype": x.dtype, "group": group, "bits": bits}


def dequantize(codes, scale, zero, meta):
    g = codes.float() * scale.float()[..., None] + zero.float()[..., None]
    x = g.reshape(*g.shape[:-2], -1)                                 # axis `dim` moved last
    dim = meta["dim"]
    return x.movedim(-1, dim).to(meta["dtype"])


def fake_quant(x, dim=-1, group=64, bits=4):
    c, s, z, m = quantize(x, dim, group, bits); return dequantize(c, s, z, m)


def pack(codes, bits):
    per = 8 // bits; c = codes.reshape(*codes.shape[:-1], codes.shape[-1] // per, per).to(torch.uint8)
    out = torch.zeros(c.shape[:-1], dtype=torch.uint8, device=codes.device)
    for i in range(per): out |= c[..., i] << (bits * i)
    return out


def unpack(packed, bits):
    per = 8 // bits; mask = 2 ** bits - 1
    c = torch.stack([(packed >> (bits * i)) & mask for i in range(per)], -1)
    return c.reshape(*packed.shape[:-1], packed.shape[-1] * per)


def packed_bytes(numel, bits, group=64):
    return numel * bits / 8 + (numel / group) * 4          # codes + FP16 scale + FP16 zero per group


def fp16_bytes(numel): return 2 * numel


def int4_ratio(group=64): return packed_bytes(1, 4, group) / 2.0          # 0.28125


def hybrid_fp16_fraction(group=64, hi_bits=16, lo_bits=2, target_bits=4):
    """Fraction a of tokens kept in FP16 so that a*2 + (1-a)*B_lo = B_int4 (bytes per element)."""
    b_t, b_lo = packed_bytes(1, target_bits, group), packed_bytes(1, lo_bits, group)
    return (b_t - b_lo) / (2.0 - b_lo)
