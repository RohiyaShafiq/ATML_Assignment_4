"""Fixed settings for PA4 Task 2.  `PA4_QUICK=1` shrinks budgets for smoke tests (never report those)."""
from __future__ import annotations
import os
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_REPO = Path(os.environ.get("PA4_DATA_REPO", ROOT / "atml-pa4-datasets-main"))
OUT = Path(os.environ.get("PA4_OUT", ROOT / "outputs"))
CACHE = Path(os.environ.get("PA4_CACHE", OUT / "cache"))     # generated MQAR training arrays
QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
SEEDS = (6304, 6305, 6306)


@dataclass(frozen=True)
class Settings:
    quick: bool = False
    ref_seed: int = 6304
    seeds: tuple = SEEDS
    # ---- Part A
    A_lengths: tuple = (256, 512, 1024, 2048, 4096, 8192)
    A_B: int = 2
    A_H: int = 4
    A_d: int = 64
    A_reps: int = 10
    A_warmup: int = 3
    A_ref_max_len: int = 4096          # dense FP32 reference is "feasible" up to here
    A_tiles: tuple = (64, 128, 256)
    # ---- Part B (assignment table)
    T: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    window: int = 64
    batch: int = 32
    updates: int = 4500
    warmup: int = 200
    peak_lr: float = 8e-4
    final_lr_frac: float = 0.15
    weight_decay: float = 0.01
    clip: float = 1.0
    eval_at: tuple = (500, 1000, 1500, 2000, 3000, 4500)
    n_test: int = 1024
    n_dev: int = 256
    sweep_T: tuple = (256, 1024, 4096, 8192)
    sweep_reps: int = 10
    # ---- Part C
    C_lengths: tuple = (2048, 4096)
    C_max_new: int = 16
    C_sink: int = 8
    C_recent: int = 64
    C_group: int = 64
    C_n_boot: int = 2000
    C_bench_reps: int = 10
    C_bench_batches: tuple = (1, 8)
    C_limit: int = 0                   # 0 = all 180 prompts
    n_boot: int = 2000

    @classmethod
    def quick_settings(cls):
        return cls(quick=True, A_lengths=(256, 512, 1024), A_reps=3, A_warmup=1, A_ref_max_len=1024,
                   A_tiles=(64, 128), updates=60, warmup=5, eval_at=(20, 40, 60), n_test=64, n_dev=32,
                   sweep_T=(256, 1024), sweep_reps=3, C_limit=6, C_bench_reps=3, C_n_boot=200, n_boot=200)


def get_settings() -> Settings:
    return Settings.quick_settings() if os.environ.get("PA4_QUICK", "0") == "1" else Settings()
