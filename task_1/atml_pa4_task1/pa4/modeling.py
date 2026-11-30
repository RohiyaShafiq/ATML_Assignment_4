"""Model loading, eligible-projection enumeration, pristine-weight snapshot/restore, parameter counting."""
from __future__ import annotations

import json
import platform
import random

import numpy as np
import torch

from .config import MODEL_ID, PROJ_NAMES, SEED


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(revision=None, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision, torch_dtype=torch.float16, attn_implementation="sdpa")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def environment_record(model, revision=None, data_summary=None):
    import transformers
    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    try:
        import huggingface_hub
        hub = huggingface_hub.__version__
    except Exception:
        hub = "?"
    return {
        "model_id": MODEL_ID, "checkpoint_revision": revision or getattr(model.config, "_commit_hash", None),
        "tokenizer": MODEL_ID, "dtype": "float16", "attention_backend": model.config._attn_implementation,
        "torch": torch.__version__, "transformers": transformers.__version__, "huggingface_hub": hub,
        "cuda": torch.version.cuda, "device": dev, "python": platform.python_version(), "seed": SEED,
        "tie_word_embeddings": bool(model.config.tie_word_embeddings),
        "data": data_summary,
    }


# ---- enumeration ------------------------------------------------------------------------------
def blocks(model):
    return model.model.layers


def eligible_names(model):
    """Ordered list of (block_idx, proj_name, module_path) for every eligible projection."""
    out = []
    for i, layer in enumerate(blocks(model)):
        for name in PROJ_NAMES:
            out.append((i, name, get_proj(model, i, name)))
    return out


def get_proj(model, i, name):
    layer = blocks(model)[i]
    return getattr(layer.self_attn, name) if name in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(layer.mlp, name)


def uid(i, name):
    return f"L{i:02d}.{name}"


def audit_model(model):
    """Verify enumeration of eligible matrices and tied weights. Returns a dict that is saved with the results."""
    elig = eligible_names(model)
    nblocks = len(blocks(model))
    assert len(elig) == nblocks * len(PROJ_NAMES)
    elig_ids = {id(m.weight) for _, _, m in elig}
    assert len(elig_ids) == len(elig), "eligible projections share storage?!"
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    assert tied == bool(model.config.tie_word_embeddings)
    n_elig = sum(m.weight.numel() for _, _, m in elig)
    # unique parameters (named_parameters de-duplicates shared tensors) -> tied weights counted once
    uniq = {id(p): p for p in model.parameters()}
    n_total = sum(p.numel() for p in uniq.values())
    n_nonelig = n_total - n_elig
    nonelig_names = [n for n, p in model.named_parameters()
                     if id(p) not in elig_ids]
    # sanity: nothing eligible appears among the "other" parameters
    assert all(not any(f".{pn}.weight" in n for pn in PROJ_NAMES) for n in nonelig_names)
    groups = sorted({"model.layers.*." + n.split(".", 3)[-1] if n.startswith("model.layers.") else n
                     for n in nonelig_names})
    return {
        "n_blocks": nblocks, "n_eligible_matrices": len(elig), "n_eligible_weights": n_elig,
        "n_total_unique_params": n_total, "n_noneligible_params": n_nonelig, "lm_head_tied_to_embeddings": tied,
        "noneligible_param_groups": groups,
        "dense_fp16_bytes": 2 * n_total,
        "shapes": {uid(i, n): list(m.weight.shape) for i, n, m in elig[:7]},
    }


# ---- pristine snapshot ------------------------------------------------------------------------
class Pristine:
    """CPU copy of everything a compression method may modify: eligible weights, all RMSNorm weights, v_proj bias.

    `restore()` copies it back so every condition starts from an independent copy of the unchanged FP16 weights.
    """

    def __init__(self, model):
        self.tensors = {}
        for name, p in model.named_parameters():
            if self._tracked(name):
                self.tensors[name] = p.detach().cpu().clone()
        self.hash = self.fingerprint(model)

    @staticmethod
    def _tracked(name):
        return (name.startswith("model.layers.") and ("norm" in name or any(f".{p}." in name for p in PROJ_NAMES)))

    def fingerprint(self, model):
        h = 0.0
        for name, p in model.named_parameters():
            if name in self.tensors:
                h += float(p.detach().double().abs().sum().item())
        return h

    def restore(self, model):
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, t in self.tensors.items():
                params[name].copy_(t.to(params[name].device))
        fp = self.fingerprint(model)
        assert abs(fp - self.hash) <= 1e-9 * max(1.0, abs(self.hash)), "model not restored to pristine weights"

    def weight(self, i, name, device="cuda"):
        key = f"model.layers.{i}." + ("self_attn." if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp.") + name + ".weight"
        return self.tensors[key].to(device)


def save_json(obj, path):
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
