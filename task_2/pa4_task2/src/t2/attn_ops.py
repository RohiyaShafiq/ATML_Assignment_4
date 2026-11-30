"""Part A operators: dense causal attention, exact tiled online-softmax attention, SDPA wrappers.

All take q,k,v of shape [B,H,L,d].  Scores / softmax statistics are kept in FP32 even for FP16 inputs
(the matmuls run in the input dtype with the backend's own accumulation).  Rows with no admissible key
return zeros (convention documented in the report; torch SDPA may return NaN there).
"""
from __future__ import annotations
import math
import torch

TINY = 1e-30


def _causal_bool(L, device, offset=0):
    return torch.ones(L, L, dtype=torch.bool, device=device).tril(offset)


def dense_causal(q, k, v, mask=None):
    """Explicit QK^T, causal mask, stable softmax (subtract row max), times V.  Materialises L x L scores."""
    d = q.shape[-1]; L = q.shape[-2]
    s = torch.matmul(q, k.transpose(-1, -2)).float() * (1.0 / math.sqrt(d))
    keep = _causal_bool(L, q.device)
    if mask is not None:
        keep = keep & mask
    s = s.masked_fill(~keep, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))       # all-masked row -> exp(-inf)=0
    e = torch.exp(s - m)
    p = e / e.sum(-1, keepdim=True).clamp_min(TINY)                   # all-masked row -> zeros
    return torch.matmul(p.to(v.dtype), v)


def tiled_causal(q, k, v, block_q=128, block_k=128, mask=None):
    """Exact blockwise forward with online softmax (running max m, normaliser l, accumulator o).
    Never materialises the L x L matrix: only one block_q x block_k tile of scores lives at a time under
    no_grad.  Under autograd every tile's intermediates are saved, so backward memory is O(L^2) again
    (reported as a limitation).  Fully-masked (above-diagonal) tiles are skipped."""
    B, H, L, d = q.shape
    scale = 1.0 / math.sqrt(d)
    out = torch.empty_like(q)
    for qs in range(0, L, block_q):
        qe = min(qs + block_q, L)
        qi = q[:, :, qs:qe]
        nq = qe - qs
        m = torch.full((B, H, nq), float("-inf"), device=q.device, dtype=torch.float32)
        l = torch.zeros((B, H, nq), device=q.device, dtype=torch.float32)
        o = torch.zeros((B, H, nq, d), device=q.device, dtype=torch.float32)
        qpos = torch.arange(qs, qe, device=q.device)[:, None]
        for ks in range(0, qe, block_k):                              # causal: key tiles beyond qe-1 skipped
            ke = min(ks + block_k, L)
            s = torch.matmul(qi, k[:, :, ks:ke].transpose(-1, -2)).float() * scale
            if ke - 1 > qs or mask is not None:                       # tile touches the diagonal / extra mask
                kpos = torch.arange(ks, ke, device=q.device)[None, :]
                keep = kpos <= qpos
                if mask is not None:
                    keep = keep & mask[qs:qe, ks:ke]
                s = s.masked_fill(~keep, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                              # exp(m - m'), 0 if m was -inf
            p = torch.exp(s - m_safe[..., None])
            l = alpha * l + p.sum(-1)
            o = alpha[..., None] * o + torch.matmul(p.to(v.dtype), v[:, :, ks:ke]).float()
            m = m_new
        out[:, :, qs:qe] = (o / l.clamp_min(TINY)[..., None]).to(q.dtype)
    return out


def sdpa(q, k, v, backend=None, mask=None):
    """torch SDPA, causal.  backend: None (auto) or one of 'flash','efficient','cudnn','math' (forced)."""
    import torch.nn.functional as F
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    bk = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}[backend]
    with sdpa_kernel([bk]):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)


def detect_sdpa_backend(q, k, v) -> str:
    """Actual backend of the *auto* dispatch, from the CUDA kernel names seen by the profiler."""
    if not q.is_cuda:
        return "cpu (math/flash-cpu; not profiled)"
    from torch.profiler import ProfilerActivity, profile
    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
        sdpa(q, k, v)
        torch.cuda.synchronize()
    names = " ".join(e.name.lower() for e in prof.events() if e.device_type.name == "CUDA") if hasattr(prof, "events") else ""
    if "flash" in names: return "flash"
    if "cutlass" in names or "efficient" in names or "mem_eff" in names or "fmha" in names: return "efficient"
    if "cudnn" in names or "sdpa" in names: return "cudnn"
    return "math (matmul+softmax kernels)"
