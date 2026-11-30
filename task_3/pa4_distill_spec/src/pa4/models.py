"""Model / tokenizer loading, LoRA construction and merging.

`PA4_TINY=1` swaps the real Qwen checkpoints for tiny random Qwen2 models and a byte-level fake
tokenizer so the *whole pipeline* can be smoke-tested on a CPU box without Hugging Face access.
Nothing in this mode is a scientific result.
"""
from __future__ import annotations

import gc
import hashlib
import os
import re
from pathlib import Path
from types import SimpleNamespace

import torch

from .config import CKPT, DATA_REPO, DRAFT_NAME, TARGET_NAME, Settings
from .utils import get_device, load_json, model_dtype

TINY = os.environ.get("PA4_TINY", "0") == "1"


# ============================================================================== fake tokenizer
class FakeTokenizer:
    """Byte-level stand-in for the Qwen tokenizer (smoke tests only)."""
    vocab_size = 512
    SPECIAL = {"<|endoftext|>": 511, "<|im_start|>": 510, "<|im_end|>": 509}
    eos_token_id = 509
    pad_token_id = 511
    padding_side = "left"
    eos_token = "<|im_end|>"

    def _enc(self, text: str) -> list[int]:
        ids = []
        parts = re.split("(" + "|".join(re.escape(k) for k in self.SPECIAL) + ")", text)
        for p in parts:
            if p in self.SPECIAL:
                ids.append(self.SPECIAL[p])
            else:
                ids.extend(p.encode("utf8"))
        return ids

    def __call__(self, text, add_special_tokens=False, **kw):
        return {"input_ids": self._enc(text)}

    def encode(self, text, add_special_tokens=False):
        return self._enc(text)

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.SPECIAL.items()}
        out, buf = [], bytearray()
        for i in ids:
            i = int(i)
            if i in inv:
                if not skip_special_tokens:
                    out.append(buf.decode("utf8", errors="replace")); buf = bytearray(); out.append(inv[i])
                else:
                    pass
            else:
                buf.append(i % 256)
        out.append(buf.decode("utf8", errors="replace"))
        return "".join(out)

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        s = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
        for m in messages:
            s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
        return s


# ============================================================================== revisions
def revisions() -> dict:
    lock = DATA_REPO / "data" / "local_source_revisions.json"
    if lock.exists():
        return load_json(lock)["revisions"]
    return {}


def _rev(key: str):
    return revisions().get(key)


def load_tokenizer(which: str = "target"):
    if TINY:
        return FakeTokenizer()
    from transformers import AutoTokenizer
    name, key = (TARGET_NAME, "model_target") if which == "target" else (DRAFT_NAME, "model_draft")
    return AutoTokenizer.from_pretrained(name, revision=_rev(key), use_fast=True)


def eos_ids(tok) -> tuple[int, ...]:
    """Fixed EOS treatment for every condition: both <|im_end|> and <|endoftext|> terminate."""
    return (int(tok.convert_tokens_to_ids("<|im_end|>")), int(tok.convert_tokens_to_ids("<|endoftext|>")))


# ============================================================================== model loading
def _tiny_model(name: str):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    is_target = name == TARGET_NAME
    cfg = Qwen2Config(vocab_size=512, hidden_size=64 if is_target else 32, intermediate_size=128 if is_target else 64,
                      num_hidden_layers=3 if is_target else 2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=2048, tie_word_embeddings=True, rope_theta=10000.0,
                      bos_token_id=511, eos_token_id=509, pad_token_id=511)
    g = torch.random.fork_rng()
    with g:
        torch.manual_seed(int(hashlib.md5(name.encode()).hexdigest()[:6], 16))
        m = Qwen2ForCausalLM(cfg)
    if os.environ.get("PA4_TINY_SHARP", "0") == "1":      # sharper logits so KL training is observable
        with torch.no_grad():
            m.model.embed_tokens.weight.mul_(8.0)
    return m


def load_lm(name_or_path: str, device=None, dtype=None):
    """Load a causal LM (frozen, eval).  Hub names resolve to pinned revisions when available."""
    device = device or get_device()
    dtype = dtype or model_dtype()
    p = Path(str(name_or_path))
    if p.exists() and p.is_dir():
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(str(p), dtype=dtype, attn_implementation="sdpa")
    elif TINY:
        m = _tiny_model(name_or_path).to(dtype)
    else:
        from transformers import AutoModelForCausalLM
        key = "model_target" if name_or_path == TARGET_NAME else "model_draft"
        m = AutoModelForCausalLM.from_pretrained(name_or_path, revision=_rev(key), dtype=dtype,
                                                 attn_implementation="sdpa")
    m = m.to(device).eval()
    for q in m.parameters():
        q.requires_grad_(False)
    return m


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def param_count(m) -> dict:
    tot = sum(p.numel() for p in m.parameters())
    tr = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {"total": int(tot), "trainable": int(tr)}


# ============================================================================== LoRA
def make_student_lora(st: Settings, seed: int, device=None):
    """Fresh original 0.5B backbone (frozen FP16) + LoRA adapters (FP32).  The adapter init depends
    only on `seed`, so off-policy and on-policy students of one seed start from the same point."""
    from peft import LoraConfig, get_peft_model
    base = load_lm(DRAFT_NAME, device)
    cfg = LoraConfig(r=st.lora_r, lora_alpha=st.lora_alpha, lora_dropout=st.lora_dropout,
                     target_modules=list(st.lora_targets), bias="none", task_type="CAUSAL_LM")
    torch.manual_seed(seed)
    model = get_peft_model(base, cfg)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    model.eval()          # dropout is 0 anyway; eval keeps behaviour identical for rollouts
    return model


def merge_adapter(adapter_dir: str | Path, out_dir: str | Path, device=None) -> dict:
    """Merge a trained LoRA adapter into a *fresh* FP16 0.5B backbone, save one merged checkpoint,
    and return numerical-error statistics against the unmerged adapter model."""
    from peft import PeftModel
    from .utils import now
    device = device or get_device()
    t0 = now()
    base = load_lm(DRAFT_NAME, device)
    peft_m = PeftModel.from_pretrained(base, str(adapter_dir))
    for n, p in peft_m.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    peft_m.eval()
    # unmerged reference logits on a fixed prompt batch (computed before merging)
    ref_ids = _fixed_probe_batch(device)
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        ref = peft_m(input_ids=ref_ids).logits.float()
    merged = peft_m.merge_and_unload()
    merged.eval()
    with torch.inference_mode():
        out = merged(input_ids=ref_ids).logits.float()
    diff = (out - ref).abs()
    p_ref, p_out = ref.softmax(-1), out.softmax(-1)
    stats = {"max_abs_logit_err": float(diff.max()), "mean_abs_logit_err": float(diff.mean()),
             "max_rel_logit_err": float((diff / ref.abs().clamp_min(1e-3)).max()),
             "mean_tv_between": float(0.5 * (p_ref - p_out).abs().sum(-1).mean()),
             "argmax_agreement": float((ref.argmax(-1) == out.argmax(-1)).float().mean()),
             "probe_shape": list(ref_ids.shape)}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    stats["merge_seconds"] = now() - t0
    del peft_m, merged, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return stats


def _fixed_probe_batch(device):
    g = torch.Generator().manual_seed(6304)
    vocab = 512 if TINY else 151000
    return torch.randint(0, min(vocab, 50000), (4, 48), generator=g).to(device)


def student_path(name: str) -> str:
    """'original' -> hub name of the unmodified draft; otherwise merged checkpoint dir."""
    if name == "original":
        return DRAFT_NAME
    return str(CKPT / f"merged_{name}")


def has_weights(path) -> bool:
    """True only if a checkpoint dir has config.json and a non-empty weight file (guards against partial Drive copies)."""
    from pathlib import Path
    p = Path(path)
    return (p / "config.json").exists() and any(f.stat().st_size > 0 for f in list(p.glob("*.safetensors")) + list(p.glob("pytorch_model*.bin")))
