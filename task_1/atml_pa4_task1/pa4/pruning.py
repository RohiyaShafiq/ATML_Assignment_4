"""Unstructured (per-output-row) pruning: magnitude, Wanda, nonuniform counts, and the 2:4 diagnostic."""
from __future__ import annotations

import torch


def magnitude_score(W):
    return W.detach().float().abs()


def wanda_score(W, col_norm):
    """S_ij = |W_ij| * ||X_j||_2.  col_norm: float32 [d_in] from the calibration inputs of this projection."""
    return W.detach().float().abs() * col_norm.float().to(W.device)[None, :]


@torch.no_grad()
def prune_rows_(W, score, k_rows):
    """Zero the k smallest-score weights in every output row (in place).

    k_rows: int (same for every row) or LongTensor [d_out] (per-row counts; used for exact-budget rounding).
    Returns the number of weights zeroed.
    """
    d_out, d_in = W.shape
    if isinstance(k_rows, int):
        k_rows = torch.full((d_out,), k_rows, dtype=torch.long, device=W.device)
    k_rows = k_rows.to(W.device)
    idx = torch.argsort(score, dim=1, stable=True)               # ascending score
    rank = torch.empty_like(idx)
    rank.scatter_(1, idx, torch.arange(d_in, device=W.device).expand(d_out, d_in))
    mask = rank < k_rows[:, None]
    W[mask] = 0
    return int(mask.sum().item())


def uniform_k(d_in, s):
    return int(round(s * d_in))


def per_row_counts(score, q, r):
    """Row counts for an allocation unit with z = q*d_out + r zeros: every row gets q, the r rows whose (q+1)-th
    smallest score is cheapest get q+1 (so rounding costs as little as possible)."""
    d_out, d_in = score.shape
    k = torch.full((d_out,), q, dtype=torch.long, device=score.device)
    if r > 0:
        assert q < d_in
        nxt = torch.sort(score, dim=1).values[:, q]
        rows = torch.argsort(nxt)[:r]
        k[rows] += 1
    return k


@torch.no_grad()
def prune_2to4_(W, score):
    """Keep the 2 highest-score weights in every group of 4 contiguous input channels (in place)."""
    d_out, d_in = W.shape
    assert d_in % 4 == 0
    sg = score.view(d_out, d_in // 4, 4)
    drop = sg.topk(2, dim=-1, largest=False).indices            # two smallest
    mask = torch.zeros_like(sg, dtype=torch.bool)
    mask.scatter_(-1, drop, True)
    mask = mask.view(d_out, d_in)
    W[mask] = 0
    return int(mask.sum().item())


@torch.no_grad()
def score_summary(score, n_sample=1_000_000, seed=0, owl_m=5.0):
    """Per-projection score distribution (quantiles on a fixed random subsample) + OWL outlier ratio."""
    flat = score.reshape(-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if flat.numel() > n_sample:
        idx = torch.randint(0, flat.numel(), (n_sample,), generator=g).to(flat.device)
        sub = flat[idx]
    else:
        sub = flat
    qs = torch.tensor([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0], device=flat.device)
    q = torch.quantile(sub.float(), qs).tolist()
    mean = float(flat.mean().item())
    return {"mean": mean, "quantiles": dict(zip(["0", "1", "5", "25", "50", "75", "95", "99", "100"], q)),
            "owl_outlier_ratio": float((flat > owl_m * mean).float().mean().item())}


@torch.no_grad()
def rel_output_error(W, W_hat, X):
    """||X (W-W_hat)^T||_F^2 / ||X W^T||_F^2 on cached dense calibration inputs X [T, d_in] (fp16)."""
    Xh = X.to(W.device)
    y = (Xh @ W.t()).float()
    e = (Xh @ (W - W_hat).t()).float()
    return float(e.pow(2).sum().item() / max(y.pow(2).sum().item(), 1e-30))
