"""Sensitivity measures for the adaptive methods (P3 pruning, Q3 mixed precision).

Allocation unit = one projection (28 blocks x 7 = 196 units) for both methods.

Measures implemented (all computed on the supplied 128-sequence C4 *calibration* manifest only):

  probe  : isolated-perturbation loss increase.  Delta_l = NLL(model with ONLY projection l perturbed) - NLL(dense),
           on the first PROBE_SEQS calibration sequences.  Perturbation = Wanda pruning at the probe sparsity (P3)
           or AWQ-scaled b-bit quantisation of that projection alone (Q3).  Cf. Molchanov et al. (2019) / HAWQ-V2 /
           BRECQ (measure the loss response of one unit at a time) -- but measured directly rather than through a
           gradient/Hessian proxy, because a direct forward-only probe needs no fp32 gradients on a 16 GB T4.
  local  : relative layer-output error ||X(W-W_hat)^T||^2/||XW^T||^2 on dense cached inputs of the projection
           (no propagation to the loss; cheap).  Alternative design, kept and reported even when it loses.
  owl    : OWL outlier ratio -- fraction of Wanda scores > M x mean (Yin et al. 2024).  P3 only.

Limitation (also stated in the README): every probe perturbs ONE unit while the rest stays dense, so interactions
between simultaneously compressed units (error compounding across blocks, shared residual stream) are not measured.
"""
from __future__ import annotations

import time

import torch

from . import config as C
from .calibration import col_norm
from .evaluation import mean_nll_ids
from .modeling import get_proj, uid
from .pruning import prune_rows_, rel_output_error, uniform_k, wanda_score
from .quantization import awq_search, fake_quant, group_defs
from .calibration import INPUT_SITE


@torch.no_grad()
def probe_pruning(model, stats, probe_ids, sparsities=C.P3_PROBE_SPARSITIES, log=print):
    t0 = time.time()
    base = mean_nll_ids(model, probe_ids)
    out = {s: {} for s in sparsities}
    n_blocks = len(model.model.layers)
    for i in range(n_blocks):
        for name in C.PROJ_NAMES:
            lin = get_proj(model, i, name)
            W0 = lin.weight.data.clone()
            score = wanda_score(W0, col_norm(stats, i, name))
            for s in sparsities:
                W = W0.clone()
                prune_rows_(W, score, uniform_k(W.shape[1], s))
                lin.weight.copy_(W)
                out[s][uid(i, name)] = mean_nll_ids(model, probe_ids) - base
            lin.weight.copy_(W0)
        if (i + 1) % 4 == 0:
            log(f"[probe-prune] block {i + 1}/{n_blocks} ({time.time() - t0:.0f}s)")
    return {"base_nll": base, "delta": {str(s): v for s, v in out.items()}, "seconds": time.time() - t0,
            "probe_tokens": sum(len(x) - 1 for x in probe_ids)}


@torch.no_grad()
def local_pruning_errors(model, stats, act_dir, sparsities=C.P3_PROBE_SPARSITIES):
    out = {str(s): {} for s in sparsities}
    for i in range(len(model.model.layers)):
        acts = torch.load(f"{act_dir}/acts_block{i:02d}.pt", map_location="cuda")
        for name in C.PROJ_NAMES:
            W = get_proj(model, i, name).weight.data
            score = wanda_score(W, col_norm(stats, i, name))
            X = acts[INPUT_SITE[name]]
            for s in sparsities:
                Wp = W.clone()
                prune_rows_(Wp, score, uniform_k(W.shape[1], s))
                out[str(s)][uid(i, name)] = rel_output_error(W, Wp, X)
        del acts
    return out


@torch.no_grad()
def owl_ratios(model, stats, m=C.OWL_M):
    out = {}
    for i in range(len(model.model.layers)):
        for name in C.PROJ_NAMES:
            W = get_proj(model, i, name).weight.data
            sc = wanda_score(W, col_norm(stats, i, name))
            out[uid(i, name)] = float((sc > m * sc.mean()).float().mean().item())
    return out


@torch.no_grad()
def probe_quant(model, stats, act_dir, probe_ids, bits_list=C.Q3_PROBE_BITS, log=print):
    """Isolated AWQ-quantisation probes: loss increase and local error of each projection at each bit width."""
    t0 = time.time()
    base = mean_nll_ids(model, probe_ids)
    delta = {str(b): {} for b in bits_list}
    local = {str(b): {} for b in bits_list}
    n_blocks = len(model.model.layers)
    for i in range(n_blocks):
        acts = torch.load(f"{act_dir}/acts_block{i:02d}.pt", map_location="cuda")
        for gd in group_defs(model.config):
            for name in gd["members"]:
                lin = get_proj(model, i, name)
                W0 = lin.weight.data.clone()
                xmean = stats[uid(i, name)]["abs_mean"]
                for b in bits_list:
                    res = awq_search([W0], [b], acts[gd["act"]], xmean, gd["share"])
                    sf = res["s_full"]
                    What = (fake_quant((W0.float() * sf[None, :]).half(), b).float() / sf[None, :]).half()
                    lin.weight.copy_(What)
                    delta[str(b)][uid(i, name)] = mean_nll_ids(model, probe_ids) - base
                    local[str(b)][uid(i, name)] = res["rel_err"][0]
                lin.weight.copy_(W0)
        del acts
        if (i + 1) % 4 == 0:
            log(f"[probe-quant] block {i + 1}/{n_blocks} ({time.time() - t0:.0f}s)")
    return {"base_nll": base, "delta": delta, "local": local, "seconds": time.time() - t0,
            "probe_tokens": sum(len(x) - 1 for x in probe_ids)}
