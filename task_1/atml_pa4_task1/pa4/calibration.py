"""One dense pass over the 128 calibration sequences, block by block.

Produces (all from the UNMODIFIED FP16 model, identical sequence IDs and tokenisation for every method):
  stats.pt            per projection uid: col_sq (sum_t x_tj^2, float32 [d_in]), abs_mean (mean_t |x_tj|), n_tokens
  acts/acts_blockXX.pt  seeded random subsample (ACT_CACHE_TOKENS tokens) of the dense inputs of the four distinct
                        input sites of the block: attn_in (q/k/v), o_in, mlp_in (gate/up), down_in  [fp16]
These are used by Wanda (column norms), the AWQ scale search, local layer-output errors and the OWL statistic.

Note on Wanda: the reference implementation prunes block by block and feeds the *pruned* model's activations to the
next block.  Here all activation statistics come from the dense model (a single, shared, method-independent
calibration pass); this is stated in the README and applies identically to P1(not used)/P2/P3.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .modeling import uid

INPUT_SITE = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in", "o_proj": "o_in",
              "gate_proj": "mlp_in", "up_proj": "mlp_in", "down_proj": "down_in"}
SITE_HOOK = {"attn_in": "q_proj", "o_in": "o_proj", "mlp_in": "gate_proj", "down_in": "down_proj"}


def _layer_forward(layer, h, pos, pe):
    o = layer(h, attention_mask=None, position_ids=pos, position_embeddings=pe)
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def collect(model, calib_ids, out_dir, n_tokens=C.ACT_CACHE_TOKENS, batch=8, seed=C.SEED, log=print):
    out_dir = Path(out_dir)
    (out_dir / "acts").mkdir(parents=True, exist_ok=True)
    dev = next(model.parameters()).device
    ids = torch.tensor(calib_ids, dtype=torch.long, device=dev)       # [128, 512]
    n_seq, L = ids.shape
    rng = np.random.RandomState(seed)
    sel = np.sort(rng.choice(n_seq * L, size=n_tokens, replace=False))
    t0 = time.time()
    hidden = model.model.embed_tokens(ids)                             # [128, 512, d]
    pos = torch.arange(L, device=dev)[None]
    pe = model.model.rotary_emb(hidden[:1], pos)
    stats = {}
    for i, layer in enumerate(model.model.layers):
        acc = {}
        cur = {"b0": 0}

        def make_hook(site):
            def hook(mod, args):
                x = args[0].detach()
                d = x.shape[-1]
                xf = x.reshape(-1, d)
                a = acc.setdefault(site, {"sq": torch.zeros(d, dtype=torch.float32, device=dev),
                                          "abs": torch.zeros(d, dtype=torch.float32, device=dev),
                                          "n": 0, "keep": []})
                xx = xf.float()
                a["sq"] += xx.pow(2).sum(0)
                a["abs"] += xx.abs().sum(0)
                a["n"] += xf.shape[0]
                lo, hi = cur["b0"] * L, cur["b0"] * L + xf.shape[0]
                m = (sel >= lo) & (sel < hi)
                if m.any():
                    a["keep"].append(xf[torch.from_numpy(sel[m] - lo).to(dev)].half().cpu())
            return hook

        hs = []
        for site, pname in SITE_HOOK.items():
            mod = getattr(layer.self_attn, pname) if pname in ("q_proj", "o_proj") else getattr(layer.mlp, pname)
            hs.append(mod.register_forward_pre_hook(make_hook(site)))
        new_hidden = torch.empty_like(hidden)
        for b0 in range(0, n_seq, batch):
            cur["b0"] = b0
            new_hidden[b0:b0 + batch] = _layer_forward(layer, hidden[b0:b0 + batch], pos, pe)
        for h in hs:
            h.remove()
        acts = {}
        for site, a in acc.items():
            acts[site] = torch.cat(a["keep"], 0)
            assert acts[site].shape[0] == n_tokens
        for pname, site in INPUT_SITE.items():
            a = acc[site]
            stats[uid(i, pname)] = {"col_sq": a["sq"].cpu(), "abs_mean": (a["abs"] / a["n"]).cpu(), "n_tokens": a["n"]}
        torch.save(acts, out_dir / "acts" / f"acts_block{i:02d}.pt")
        hidden = new_hidden
        if (i + 1) % 7 == 0:
            log(f"[collect] block {i + 1}/{len(model.model.layers)}  ({time.time() - t0:.0f}s)")
    # sanity check of the manual block driver against the model's own forward (final norm output)
    ref = model.model(input_ids=ids[:2], use_cache=False).last_hidden_state
    mine = model.model.norm(hidden[:2])
    rel = float(((ref - mine).float().norm() / ref.float().norm()).item())
    assert rel < 2e-2, f"manual block driver disagrees with model forward (rel diff {rel:.3e})"
    torch.save(stats, out_dir / "stats.pt")
    meta = {"seconds": time.time() - t0, "n_tokens_cached": n_tokens, "token_sample_seed": seed,
            "driver_vs_model_rel_diff": rel, "calibration_tokens": int(n_seq * L)}
    return stats, meta


def load_stats(out_dir):
    return torch.load(Path(out_dir) / "stats.pt", map_location="cpu")


def col_norm(stats, i, name):
    return stats[uid(i, name)]["col_sq"].sqrt()
