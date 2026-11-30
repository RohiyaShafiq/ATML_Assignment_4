from __future__ import annotations
import json, gzip, platform, time
from pathlib import Path
import numpy as np
import torch


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now():
    sync()
    return time.perf_counter()


def read_jsonl(p):
    p = Path(p)
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _dflt(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    if isinstance(o, torch.Tensor): return o.tolist()
    if isinstance(o, (tuple, set)): return list(o)
    if isinstance(o, torch.dtype): return str(o)
    raise TypeError(type(o))


def save_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=1, default=_dflt)


def load_json(p):
    with open(p, encoding="utf8") as f:
        return json.load(f)


def env_record(extra=None):
    import transformers
    r = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
         "cuda": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
         "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "reference_seed": 6304}
    try:
        import huggingface_hub; r["huggingface_hub"] = huggingface_hub.__version__
    except Exception: pass
    if extra: r.update(extra)
    return r


def paired_bootstrap(arrays, stat, n_boot=2000, seed=6304, alpha=0.05):
    arrays = [np.asarray(a) for a in arrays]; n = len(arrays[0])
    point = float(stat(*arrays)); rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n); vals[b] = stat(*[a[idx] for a in arrays])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": point, "lo": float(lo), "hi": float(hi), "n": int(n), "n_boot": n_boot}


def fmt_ci(d, nd=3):
    return f"{d['estimate']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def mem_reset():
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


def mem_peak():
    if not torch.cuda.is_available(): return {"allocated_mb": 0.0, "reserved_mb": 0.0}
    return {"allocated_mb": torch.cuda.max_memory_allocated() / 2**20, "reserved_mb": torch.cuda.max_memory_reserved() / 2**20}


def md(df, nd=3):
    import math
    if df is None or len(df) == 0: return "_(empty)_\n"
    cols = list(df.columns)
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "nan" if math.isnan(v) else (f"{v:.{nd}f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}")
        return str(v)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return "\n".join(L) + "\n"
