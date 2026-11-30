"""Small decoder-only Transformers for MQAR (2 layers, d=128, 4 heads, dh=32), with pluggable attention kinds:
dense | window | linear (ELU+1) | sparse (local+dilated) | b3 (hybrid: window heads + gated delta-rule heads)."""
from __future__ import annotations
import math
import torch, torch.nn as nn, torch.nn.functional as F


def sinusoid(L, d, device, dtype=torch.float32):
    pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device); pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


# ---------------------------------------------------------------- attention kernels  [B,h,L,dh]
def band_mask(L, W, device, dilation=None, far=None):
    i = torch.arange(L, device=device)[:, None]; j = torch.arange(L, device=device)[None, :]
    m = (j <= i) & (i - j < W)
    if dilation is not None:
        m = m | ((j <= i) & ((i - j) % dilation == 0) & (i - j < far))
    return m


def masked_sdpa(q, k, v, mask):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def window_attn(q, k, v, W):
    """Exact sliding-window (query i sees keys i-W+1..i) in O(L*W): each W-block of queries attends to its own
    and the previous key block."""
    B, h, L, d = q.shape
    pad = (-L) % W; Lp = L + pad
    if pad:
        q, k, v = [F.pad(x, (0, 0, 0, pad)) for x in (q, k, v)]
    nb = Lp // W
    qb = q.view(B, h, nb, W, d)
    kb, vb = k.view(B, h, nb, W, d), v.view(B, h, nb, W, d)
    kprev = torch.cat([torch.zeros_like(kb[:, :, :1]), kb[:, :, :-1]], 2); vprev = torch.cat([torch.zeros_like(vb[:, :, :1]), vb[:, :, :-1]], 2)
    kk = torch.cat([kprev, kb], 3); vv = torch.cat([vprev, vb], 3)             # [B,h,nb,2W,d]
    qi = torch.arange(W, device=q.device)[:, None] + W                        # query abs offset within 2W frame
    kj = torch.arange(2 * W, device=q.device)[None, :]
    m = (kj <= qi) & (qi - kj < W)                                            # [W,2W]
    blk0 = torch.ones(nb, 1, 1, dtype=torch.bool, device=q.device); blk0[0] = False  # first block has no previous keys
    full = m[None] & ~((kj < W)[None] & ~blk0)                                # remove previous half for block 0
    o = F.scaled_dot_product_attention(qb.reshape(B * h, nb, W, d), kk.reshape(B * h, nb, 2 * W, d),
                                       vv.reshape(B * h, nb, 2 * W, d), attn_mask=full[None].expand(B * h, -1, -1, -1))
    return o.reshape(B, h, Lp, d)[:, :, :L]


def elu_linear(q, k, v, chunk=128, eps=1e-6):
    """Causal linear attention with phi=ELU+1, chunked: intra-chunk masked parallel + running state (exactly equal
    to the recurrence S_t=S_{t-1}+phi(k_t)v_t^T, z_t=z_{t-1}+phi(k_t), o_t=phi(q_t)S_t/(phi(q_t).z_t+eps))."""
    B, h, L, d = q.shape
    pq, pk = F.elu(q.float()) + 1, F.elu(k.float()) + 1; vf = v.float()
    S = torch.zeros(B, h, d, d, device=q.device); z = torch.zeros(B, h, d, device=q.device)
    outs = []
    for s in range(0, L, chunk):
        e = min(s + chunk, L); a, b, c = pq[:, :, s:e], pk[:, :, s:e], vf[:, :, s:e]
        att = torch.matmul(a, b.transpose(-1, -2)).tril()
        num = torch.matmul(a, S) + torch.matmul(att, c)
        den = (a * z[:, :, None]).sum(-1) + att.sum(-1)
        outs.append(num / (den[..., None] + eps))
        S = S + torch.matmul(b.transpose(-1, -2), c); z = z + b.sum(2)
    return torch.cat(outs, 2).to(q.dtype)


def elu_linear_recurrent(q, k, v, eps=1e-6):
    B, h, L, d = q.shape
    pq, pk = F.elu(q.float()) + 1, F.elu(k.float()) + 1; vf = v.float()
    S = torch.zeros(B, h, d, d, device=q.device); z = torch.zeros(B, h, d, device=q.device); o = []
    for t in range(L):
        S = S + pk[:, :, t, :, None] * vf[:, :, t, None, :]; z = z + pk[:, :, t]
        o.append(((pq[:, :, t, :, None] * S).sum(-2)) / ((pq[:, :, t] * z).sum(-1, keepdim=True) + eps))
    return torch.stack(o, 2).to(q.dtype)


def delta_rule(q, k, v, beta, alpha):
    """Gated delta rule: S_t = alpha_t * S_{t-1}(I - beta_t k k^T) + beta_t v k^T ;  o_t = S_t q_t.  k,q L2-normalised.
    q,k,v: [B,h,L,d]; beta,alpha: [B,h,L].  State per head: d x d floats (independent of L)."""
    B, h, L, d = q.shape
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1); v = v.float()
    S = torch.zeros(B, h, d, d, device=q.device); out = []
    for t in range(L):
        kt, vt = k[:, :, t], v[:, :, t]
        b = beta[:, :, t, None]; a = alpha[:, :, t, None, None]
        Sk = torch.einsum("bhvk,bhk->bhv", S, kt)
        S = a * (S - (b * Sk)[..., None] * kt[:, :, None, :]) + (b * vt)[..., None] * kt[:, :, None, :]
        out.append(torch.einsum("bhvk,bhk->bhv", S, q[:, :, t]))
    return torch.stack(out, 2)


# ---------------------------------------------------------------- layer
class Attn(nn.Module):
    def __init__(self, kind, d_model, n_heads, window=64):
        super().__init__()
        self.kind, self.h, self.dh, self.W = kind, n_heads, d_model // n_heads, window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False); self.o = nn.Linear(d_model, d_model, bias=False)
        if kind == "b3":
            self.n_loc = n_heads // 2                                  # heads 0..n_loc-1: window; rest: gated delta rule
            self.gate = nn.Linear(d_model, 2 * (n_heads - self.n_loc))  # beta, alpha per delta head

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        K = self.kind
        if K == "dense": y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif K == "window": y = window_attn(q, k, v, self.W)
        elif K == "linear": y = elu_linear(q, k, v)
        elif K == "sparse":
            h2 = self.h // 2
            m1 = band_mask(L, 32, x.device); m2 = band_mask(L, 16, x.device, dilation=8, far=256)
            y = torch.cat([masked_sdpa(q[:, :h2], k[:, :h2], v[:, :h2], m1), masked_sdpa(q[:, h2:], k[:, h2:], v[:, h2:], m2)], 1)
        elif K == "b3":
            n = self.n_loc
            y1 = window_attn(q[:, :n], k[:, :n], v[:, :n], self.W)
            g = self.gate(x).view(B, L, 2, self.h - n).permute(2, 0, 3, 1)       # [2,B,hd,L]
            beta = torch.sigmoid(g[0]); alpha = 1 - 0.1 * torch.sigmoid(g[1])      # alpha in (0.9,1): slow forgetting
            y2 = delta_rule(q[:, n:], k[:, n:], v[:, n:], beta, alpha).to(x.dtype)
            y = torch.cat([y1, y2], 1)
        else: raise ValueError(K)
        return self.o(y.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    def __init__(self, kind, d, h, W):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(kind, d, h, W)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x)); return x + self.mlp(self.n2(x))


class MQARNet(nn.Module):
    def __init__(self, kind, vocab=256, d=128, h=4, layers=2, window=64, n_cls=64):
        super().__init__()
        self.d = d; self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(kind, d, h, window) for _ in range(layers)])
        self.nf = nn.LayerNorm(d); self.head = nn.Linear(d, n_cls)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None: nn.init.zeros_(m.bias)

    def forward(self, tok):
        x = self.emb(tok.long()) + sinusoid(tok.shape[1], self.d, tok.device)
        for b in self.blocks: x = b(x)
        return self.head(self.nf(x))            # logits for every position; loss only at query positions


def n_params(m): return sum(p.numel() for p in m.parameters())


def inference_state_floats(kind, d=128, h=4, layers=2, W=64, L=256):
    """Per-sequence attention state/cache floats (K,V or recurrent state) at context length L."""
    dh = d // h
    per = {"dense": h * 2 * L * dh, "window": h * 2 * min(W, L) * dh, "linear": h * (dh * dh + dh),
           "sparse": (h // 2) * 2 * 32 * dh + (h - h // 2) * 2 * min(L, 2 * 16 + 256 // 8) * dh,
           "b3": (h // 2) * 2 * min(W, L) * dh + (h - h // 2) * dh * dh}[kind]
    return per * layers
