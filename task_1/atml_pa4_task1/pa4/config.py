"""Central constants. Nothing here depends on torch."""
from __future__ import annotations

SEED = 6304
MODEL_ID = "Qwen/Qwen2.5-1.5B"
PROJ_NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN_PROJ = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_PROJ = ["gate_proj", "up_proj", "down_proj"]

GROUP_SIZE = 128                 # quantization group size along input columns
AWQ_GRID = [i / 20 for i in range(20)]   # alpha in {0, 0.05, ..., 0.95}  (AWQ default n_grid=20)
AWQ_X_EPS = 1e-4

PRUNE_SPARSITIES = [0.25, 0.50, 0.75]
P3_SPARSITIES = [0.50, 0.75]
S_MIN, S_MAX = 0.10, 0.85        # per-allocation-unit bounds for P3
QUANT_BITS = [8, 4, 3]
MIXED_BITS = [2, 3, 4, 8]

# ---- calibration / probe sizes (all drawn from the supplied manifests, fixed order) -------------
ACT_CACHE_TOKENS = 4096          # random token subsample (seeded) of the 128x512 calibration tokens
                                 # whose dense inputs are cached per block for AWQ search / local errors
PROBE_SEQS = 16                  # first PROBE_SEQS calibration sequences used for isolated-perturbation probes
P3_PROBE_SPARSITIES = [0.50, 0.75]
Q3_PROBE_BITS = [2, 3, 4, 8]
OWL_M = 5.0                      # OWL outlier threshold multiple of the mean Wanda score
P3_EXPONENTS = [1.5, 2.0, 3.0, 5.0]
P3_DESIGNS = ["probe", "local", "owl"]
Q3_DESIGNS = ["probe", "local"]
SENS_FLOOR = 1e-4                # floor on delta-NLL (nats) so that noise cannot give zero/negative cost

# ---- evaluation ------------------------------------------------------------------------------
HELLASWAG_FULL = 2000
HELLASWAG_DIAG = 512
PPL_BATCH = 4
HS_BATCH = 32
BOOTSTRAP_B = 10000

# ---- latency ---------------------------------------------------------------------------------
PREFILL_LENGTHS = [512, 2048]
DECODE_PROMPT = 512
DECODE_TOKENS = 64
TIMING_REPS = 5
TIMING_WARMUP = 2

# ---- which conditions get the full 2,000-example HellaSwag run --------------------------------
FULL_HELLASWAG = {
    "baseline",
    "P1_s50", "P2_s50", "P3_s50",
    "Q1_b4", "Q2_b4", "Q3_b4",
    "Q1_b3", "Q2_b3", "Q3_b3",
}
