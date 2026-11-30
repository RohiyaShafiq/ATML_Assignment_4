"""Fixed experimental settings for PA4 Task 3 (policy distillation + speculative decoding).

Every number in `Settings` comes from the assignment text.  `Settings.quick()` is a *smoke-test*
variant that shrinks budgets so the whole pipeline can be exercised in a few minutes; results
produced with it must never be reported as final results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

TARGET_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

ROOT = Path(__file__).resolve().parents[2]
DATA_REPO = Path(os.environ.get("PA4_DATA_REPO", ROOT / "atml-pa4-datasets-main"))
OUT = Path(os.environ.get("PA4_OUT", ROOT / "outputs"))
# Large merged checkpoints.  On Colab you may want these on local disk (/content) for speed;
# default is inside OUT so everything persists on Drive.
CKPT = Path(os.environ.get("PA4_CKPT", OUT / "checkpoints"))

METHODS = ("off", "on")                 # off-policy / on-policy
STUDENT_NAMES = ("original", "off_6304", "off_6305", "on_6304", "on_6305")


@dataclass(frozen=True)
class Settings:
    quick: bool = False
    # ---- seeds -------------------------------------------------------------------------
    ref_seed: int = 6304
    seeds: tuple = (6304, 6305)
    # ---- distillation budget (assignment table) ------------------------------------------
    quota_math: int = 30_000
    quota_short: int = 10_000
    cap_math: int = 192
    cap_short: int = 32
    temperature: float = 1.0
    top_p: float = 1.0
    update_tokens: int = 256               # one optimizer update per 256 teacher-scored tokens
    lr: float = 3e-4
    weight_decay: float = 0.01
    clip: float = 1.0
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    # ---- evaluation ------------------------------------------------------------------------
    gammas: tuple = (2, 4)
    bench_new_tokens: int = 64
    bench_reps: int = 2
    n_diag_math: int = 24                  # fixed-64-token (EOS ignored) timing diagnostic
    qa_cap_math: int = 512
    qa_cap_short: int = 32
    n_test_math: int = 60
    n_test_short: int = 60
    # ---- sampler validation -------------------------------------------------------------------
    toy_n: int = 100_000
    toy_alpha: float = 0.01
    # ---- statistics ---------------------------------------------------------------------------------
    n_boot: int = 2000
    # ---- prefix banks -----------------------------------------------------------------------------
    bank_cap: int = 192
    bank_bins: tuple = ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16))   # as in setup_data.py
    # ---- step-cost measurement -----------------------------------------------------------------
    cost_lengths: tuple = (32, 128, 512)
    cost_reps: int = 40

    @classmethod
    def quick_settings(cls) -> "Settings":
        return cls(quick=True, quota_math=1_500, quota_short=500, toy_n=20_000, n_boot=300,
                   n_test_math=6, n_test_short=6, n_diag_math=3, qa_cap_math=96, cost_reps=8,
                   cost_lengths=(32, 96), bench_reps=2)

    def with_(self, **kw) -> "Settings":
        return replace(self, **kw)


def get_settings() -> Settings:
    return Settings.quick_settings() if os.environ.get("PA4_QUICK", "0") == "1" else Settings()
