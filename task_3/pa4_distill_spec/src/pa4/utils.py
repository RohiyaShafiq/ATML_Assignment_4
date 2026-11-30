"""Generic helpers: seeding, synchronized timing, JSON/JSONL IO, environment record, bootstrap."""
from __future__ import annotations

import gzip
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch


# ----------------------------------------------------------------------------- devices / dtype
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_dtype() -> torch.dtype:
    # The assignment fixes an FP16 frozen backbone.  CPU smoke tests fall back to FP32.
    return torch.float16 if torch.cuda.is_available() else torch.float32


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now() -> float:
    """Synchronized wall clock (seconds)."""
    sync()
    return time.perf_counter()


class Timer:
    """Context manager that synchronizes CUDA before and after the timed block."""

    def __init__(self, store: dict | None = None, key: str | None = None):
        self.store, self.key, self.dt = store, key, 0.0

    def __enter__(self):
        self.t0 = now()
        return self

    def __exit__(self, *exc):
        self.dt = now() - self.t0
        if self.store is not None and self.key is not None:
            self.store[self.key] = self.store.get(self.key, 0.0) + self.dt


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_gen(seed: int, device: torch.device | None = None) -> torch.Generator:
    device = device or get_device()
    g = torch.Generator(device=device)
    g.manual_seed(int(seed) % (2**63 - 1))
    return g


# ----------------------------------------------------------------------------- IO
def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path: str | Path):
    with open(path, encoding="utf8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path,)):
        return str(o)
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not serialisable: {type(o)}")


# ----------------------------------------------------------------------------- environment record
def env_record(extra: dict | None = None) -> dict:
    import transformers

    rec = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model_dtype": str(model_dtype()),
        "attention_backend": "sdpa",
        "reference_seed": 6304,
    }
    try:
        import huggingface_hub
        rec["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    try:
        import peft
        rec["peft"] = peft.__version__
    except Exception:
        pass
    try:
        from .config import DATA_REPO
        lock = DATA_REPO / "data" / "local_source_revisions.json"
        if lock.exists():
            rec["hf_revisions"] = load_json(lock)["revisions"]
    except Exception:
        pass
    if extra:
        rec.update(extra)
    return rec


# ----------------------------------------------------------------------------- statistics
def paired_bootstrap(arrays: Sequence[np.ndarray], stat: Callable[..., float], n_boot: int = 2000,
                     seed: int = 6304, alpha: float = 0.05) -> dict:
    """Bootstrap over *prompts* (axis 0 of every array, which must be aligned/paired).

    `stat(*resampled_arrays)` -> float.  Returns point estimate and percentile interval.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    assert all(len(a) == n for a in arrays), "paired arrays must have equal length"
    point = float(stat(*arrays))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stat(*[a[idx] for a in arrays])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": point, "lo": float(lo), "hi": float(hi), "n": int(n)}


def fmt_ci(d: dict, nd: int = 3) -> str:
    return f"{d['estimate']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def gpu_mem_gb() -> dict:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "peak_allocated_gb": 0.0}
    return {"allocated_gb": torch.cuda.memory_allocated() / 2**30,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2**30}


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def done_marker(path: str | Path) -> bool:
    return Path(path).exists()
