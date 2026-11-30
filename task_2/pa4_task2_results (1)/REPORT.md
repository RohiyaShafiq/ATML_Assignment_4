# PA4 Task 2 - Efficient Attention and Context Memory: results

*Generated from files in `outputs/`. quick_mode=False* 


## Part A - attention operators

Worst-case error vs the FP32 dense reference (max over L), per dtype/method:

| dtype | method | out_max_abs | out_rel_l2 | dQ_rel_l2 | dK_rel_l2 | dV_rel_l2 |
|---|---|---|---|---|---|---|
| fp16 | dense | 0.002 | 4.64e-04 | 5.70e-04 | 5.73e-04 | 5.21e-04 |
| fp16 | sdpa_auto | 0.001 | 2.60e-04 | 4.50e-04 | 4.39e-04 | 3.57e-04 |
| fp16 | sdpa_efficient | 0.001 | 2.60e-04 | 4.50e-04 | 4.39e-04 | 3.57e-04 |
| fp16 | sdpa_math | 9.52e-04 | 2.02e-04 | 2.99e-04 | 2.98e-04 | 2.95e-04 |
| fp16 | tiled128 | 0.002 | 5.07e-04 | 8.63e-04 | 8.80e-04 | 7.31e-04 |
| fp16 | tiled256 | 0.002 | 5.08e-04 | 7.94e-04 | 8.14e-04 | 6.67e-04 |
| fp16 | tiled64 | 0.002 | 5.07e-04 | 9.88e-04 | 0.001 | 8.48e-04 |
| fp32 | dense | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fp32 | sdpa_auto | 7.90e-07 | 6.21e-07 | 8.34e-07 | 1.52e-06 | 1.52e-06 |
| fp32 | sdpa_efficient | 7.90e-07 | 6.21e-07 | 8.34e-07 | 1.52e-06 | 1.52e-06 |
| fp32 | sdpa_math | 7.75e-07 | 6.30e-07 | 7.92e-07 | 2.14e-06 | 2.13e-06 |
| fp32 | tiled128 | 7.75e-07 | 4.66e-07 | 6.25e-07 | 1.52e-06 | 1.50e-06 |
| fp32 | tiled256 | 8.05e-07 | 4.81e-07 | 6.37e-07 | 1.52e-06 | 1.48e-06 |
| fp32 | tiled64 | 7.45e-07 | 4.59e-07 | 6.22e-07 | 1.52e-06 | 1.50e-06 |


Unavailable / failed configurations (reported, not hidden):

| dtype | L | method | status |
|---|---|---|---|
| fp32 | 256 | sdpa_flash | unsupported: flash needs fp16/bf16 |
| fp32 | 256 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |
| fp32 | 8192 | dense | OOM |
| fp16 | 256 | sdpa_flash | unsupported: No available kernel. Aborting execution. |
| fp16 | 256 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |
| fp16 | 8192 | dense | OOM |


Causality (change of past outputs when future K/V are replaced; must be 0):

| dtype | method | max_abs_change_in_past_outputs |
|---|---|---|
| fp32 | dense | 0.000 |
| fp32 | tiled64 | 0.000 |
| fp32 | sdpa_auto | 0.000 |
| fp32 | sdpa_math | 0.000 |
| fp16 | dense | 0.000 |
| fp16 | tiled64 | 0.000 |
| fp16 | sdpa_auto | 0.000 |
| fp16 | sdpa_math | 0.000 |


Edge cases:

| case | dtype | method | finite | rel_l2_vs_fp32_dense | note |
|---|---|---|---|---|---|
| extreme_scores(scale=1.0) | fp32 | dense | True | 0.000 | None |
| extreme_scores(scale=1.0) | fp32 | tiled64 | True | 1.82e-07 | None |
| extreme_scores(scale=1.0) | fp32 | sdpa_auto | True | 2.11e-07 | None |
| extreme_scores(scale=6.0) | fp32 | dense | True | 0.000 | None |
| extreme_scores(scale=6.0) | fp32 | tiled64 | True | 5.81e-08 | None |
| extreme_scores(scale=6.0) | fp32 | sdpa_auto | True | 3.06e-07 | None |
| extreme_scores(scale=20.0) | fp32 | dense | True | 0.000 | None |
| extreme_scores(scale=20.0) | fp32 | tiled64 | True | 1.28e-08 | None |
| extreme_scores(scale=20.0) | fp32 | sdpa_auto | True | 1.13e-06 | None |
| all_masked_rows(0..7) | fp32 | dense | True | 0.000 | masked rows are zeros |
| all_masked_rows(0..7) | fp32 | tiled64 | True | 1.81e-07 | masked rows are zeros |
| all_masked_rows(0..7) | fp32 | sdpa_auto(bool attn_mask) | True | 2.04e-07 | masked rows are zeros |
| extreme_scores(scale=1.0) | fp16 | dense | True | 4.20e-04 | None |
| extreme_scores(scale=1.0) | fp16 | tiled64 | True | 4.35e-04 | None |
| extreme_scores(scale=1.0) | fp16 | sdpa_auto | True | 2.43e-04 | None |
| extreme_scores(scale=6.0) | fp16 | dense | True | 0.003 | None |
| extreme_scores(scale=6.0) | fp16 | tiled64 | True | 0.003 | None |
| extreme_scores(scale=6.0) | fp16 | sdpa_auto | True | 1.38e-04 | None |
| extreme_scores(scale=20.0) | fp16 | dense | True | 0.008 | None |
| extreme_scores(scale=20.0) | fp16 | tiled64 | True | 0.008 | None |
| extreme_scores(scale=20.0) | fp16 | sdpa_auto | True | 4.53e-05 | None |
| all_masked_rows(0..7) | fp16 | dense | True | 4.59e-04 | masked rows are zeros |
| all_masked_rows(0..7) | fp16 | tiled64 | True | 4.83e-04 | masked rows are zeros |
| all_masked_rows(0..7) | fp16 | sdpa_auto(bool attn_mask) | True | 2.58e-04 | masked rows are zeros |


Benchmark (B=2,H=4,d=64; median of timed reps after warm-up; CUDA events; peak memory = torch.cuda.max_memory_allocated). Forward:

| dtype | L | dense | sdpa_auto | sdpa_efficient | sdpa_math | tiled128 | tiled256 | tiled64 |
|---|---|---|---|---|---|---|---|---|
| fp16 | 256 | 0.986 | 0.148 | 0.215 | 0.839 | 3.725 | 1.507 | 12.096 |
| fp16 | 512 | 0.980 | 0.182 | 0.218 | 1.108 | 8.443 | 2.794 | 34.170 |
| fp16 | 1024 | 3.138 | 0.335 | 0.376 | 2.845 | 29.503 | 8.054 | 94.242 |
| fp16 | 2048 | 10.854 | 0.956 | 0.967 | 10.024 | 90.819 | 25.995 | 482.950 |
| fp16 | 4096 | 42.323 | 1.716 | 1.585 | 31.124 | 355.066 | 128.464 | 1477.097 |
| fp16 | 8192 | 168.804 | 4.534 | 5.153 | 129.525 | 1465.562 | 345.878 | 6077.805 |
| fp32 | 256 | 0.866 | 0.287 | 0.291 | 0.706 | 3.833 | 1.328 | 9.778 |
| fp32 | 512 | 1.139 | 0.484 | 0.515 | 0.991 | 11.139 | 2.530 | 32.498 |
| fp32 | 1024 | 2.858 | 1.066 | 0.740 | 2.258 | 23.154 | 7.258 | 83.424 |
| fp32 | 2048 | 10.190 | 2.170 | 1.644 | 7.235 | 86.432 | 23.754 | 425.713 |
| fp32 | 4096 | 40.083 | 5.688 | 5.855 | 27.853 | 319.977 | 109.709 | 1252.916 |
| fp32 | 8192 | 166.202 | 24.306 | 24.342 | 121.361 | 1230.478 | 407.158 | 5055.071 |


Forward+backward:

| dtype | L | dense | sdpa_auto | sdpa_efficient | sdpa_math | tiled128 | tiled256 | tiled64 |
|---|---|---|---|---|---|---|---|---|
| fp16 | 256 | 3.228 | 0.970 | 1.009 | 2.374 | 11.568 | 4.228 | 36.110 |
| fp16 | 512 | 3.781 | 0.917 | 1.036 | 2.457 | 25.064 | 8.733 | 133.608 |
| fp16 | 1024 | 9.405 | 1.520 | 1.598 | 5.068 | 90.796 | 25.215 | 314.643 |
| fp16 | 2048 | 34.818 | 3.943 | 3.968 | 16.170 | 310.597 | 119.350 | 1195.066 |
| fp16 | 4096 | 137.131 | 7.257 | 7.151 | 60.232 | 1209.071 | 306.954 | 5276.080 |
| fp16 | 8192 | nan | 24.087 | 24.005 | 250.521 | 4963.641 | 1264.232 | 20271.941 |
| fp32 | 256 | 3.017 | 1.143 | 1.183 | 1.968 | 10.571 | 3.818 | 32.964 |
| fp32 | 512 | 3.867 | 1.829 | 1.859 | 2.289 | 22.846 | 7.992 | 108.774 |
| fp32 | 1024 | 9.664 | 4.330 | 3.184 | 4.331 | 77.283 | 22.398 | 284.768 |
| fp32 | 2048 | 34.643 | 6.950 | 6.805 | 14.800 | 283.576 | 75.343 | 1105.451 |
| fp32 | 4096 | 135.608 | 24.986 | 24.895 | 57.383 | 1085.343 | 277.793 | 4304.808 |
| fp32 | 8192 | nan | 101.218 | 101.140 | 255.045 | 4366.618 | 1113.869 | 18879.609 |


Peak allocated MB (forward):

| dtype | L | dense | sdpa_auto | sdpa_efficient | sdpa_math | tiled128 | tiled256 | tiled64 |
|---|---|---|---|---|---|---|---|---|
| fp16 | 256 | 24.800 | 17.800 | 17.800 | 24.300 | 20.000 | 24.400 | 18.500 |
| fp16 | 512 | 47.500 | 19.300 | 19.300 | 41.800 | 21.500 | 27.900 | 20.000 |
| fp16 | 1024 | 135.300 | 22.300 | 22.300 | 105.300 | 24.500 | 30.900 | 23.000 |
| fp16 | 2048 | 480.300 | 28.300 | 28.300 | 346.300 | 30.500 | 36.900 | 29.000 |
| fp16 | 4096 | 1848.400 | 40.300 | 40.300 | 1284.300 | 42.500 | 48.900 | 41.000 |
| fp16 | 8192 | 7296.500 | 64.300 | 64.300 | 4984.300 | 66.500 | 72.900 | 65.000 |
| fp32 | 256 | 24.800 | 18.800 | 18.800 | 23.500 | 21.000 | 25.400 | 19.500 |
| fp32 | 512 | 45.500 | 21.300 | 21.300 | 40.300 | 23.500 | 29.900 | 22.000 |
| fp32 | 1024 | 123.300 | 26.300 | 26.300 | 102.300 | 28.500 | 34.900 | 27.000 |
| fp32 | 2048 | 424.300 | 36.300 | 36.300 | 340.300 | 38.500 | 44.900 | 37.000 |
| fp32 | 4096 | 1608.400 | 56.300 | 56.300 | 1272.300 | 58.500 | 64.900 | 57.000 |
| fp32 | 8192 | 6304.500 | 96.300 | 96.300 | 4960.300 | 98.500 | 104.900 | 97.000 |


Dispatched backend of `sdpa_auto`:

| dtype | L | auto_sdpa_backend |
|---|---|---|
| fp32 | 256 | efficient |
| fp32 | 512 | efficient |
| fp32 | 1024 | efficient |
| fp32 | 2048 | efficient |
| fp32 | 4096 | efficient |
| fp32 | 8192 | efficient |
| fp16 | 256 | efficient |
| fp16 | 512 | efficient |
| fp16 | 1024 | efficient |
| fp16 | 2048 | efficient |
| fp16 | 4096 | efficient |
| fp16 | 8192 | efficient |


Failed/OOM/unsupported cases:

| dtype | L | method | phase | status |
|---|---|---|---|---|
| fp32 | 256 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 256 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp32 | 512 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 512 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp32 | 1024 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 1024 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp32 | 2048 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 2048 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp32 | 4096 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 4096 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp32 | 8192 | dense | forward+backward | OOM |
| fp32 | 8192 | sdpa_flash | nan | unsupported: flash needs fp16/bf16 |
| fp32 | 8192 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 256 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 256 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 512 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 512 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 1024 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 1024 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 2048 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 2048 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 4096 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 4096 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 8192 | dense | forward+backward | OOM |
| fp16 | 8192 | sdpa_flash | forward | unsupported: No available kernel. Aborting execution. |
| fp16 | 8192 | sdpa_cudnn | forward | unsupported: No available kernel. Aborting execution. |


## Part B - MQAR

Test query accuracy, mean over 3 seeds (per-seed values, SDs and per-distance accuracies in `report/*.csv`):

| regime | K | b3 | dense | linear | sparse | window |
|---|---|---|---|---|---|---|
| far | 4 | 0.214 | 0.247 | 0.249 | 0.152 | 0.013 |
| far | 8 | 0.114 | 0.124 | 0.126 | 0.102 | 0.016 |
| far | 16 | 0.058 | 0.066 | 0.064 | 0.059 | 0.014 |
| mixed | 4 | 0.216 | 0.245 | 0.243 | 0.153 | 0.089 |
| mixed | 8 | 0.114 | 0.122 | 0.125 | 0.102 | 0.062 |
| mixed | 16 | 0.058 | 0.061 | 0.064 | 0.058 | 0.037 |
| near | 4 | 0.219 | 0.253 | 0.247 | 0.149 | 0.166 |
| near | 8 | 0.120 | 0.132 | 0.132 | 0.102 | 0.113 |
| near | 16 | 0.068 | 0.075 | 0.074 | 0.059 | 0.071 |


Per-seed SD of query accuracy:

| regime | K | b3 | dense | linear | sparse | window |
|---|---|---|---|---|---|---|
| far | 4 | 0.013 | 0.002 | 0.002 | 0.013 | 0.001 |
| far | 8 | 0.000 | 0.004 | 0.004 | 0.001 | 0.001 |
| far | 16 | 0.001 | 0.002 | 0.001 | 0.001 | 0.002 |
| mixed | 4 | 0.010 | 0.001 | 0.002 | 0.010 | 0.010 |
| mixed | 8 | 0.003 | 0.002 | 0.002 | 0.002 | 0.000 |
| mixed | 16 | 0.001 | 0.002 | 0.001 | 0.001 | 0.001 |
| near | 4 | 0.014 | 0.006 | 0.001 | 0.013 | 0.016 |
| near | 8 | 0.002 | 0.003 | 0.002 | 0.001 | 0.007 |
| near | 16 | 0.004 | 0.001 | 0.003 | 0.002 | 0.002 |


Paired bootstrap over test sequences (mean per-sequence query-accuracy difference, 95% CI):

| A | B | regime | diff | lo | hi | n_seq |
|---|---|---|---|---|---|---|
| b3 | window | near | 0.019 | 0.017 | 0.021 | 3072 |
| b3 | window | far | 0.114 | 0.111 | 0.117 | 3072 |
| b3 | window | mixed | 0.067 | 0.064 | 0.070 | 3072 |
| b3 | dense | near | -0.017 | -0.020 | -0.015 | 3072 |
| b3 | dense | far | -0.017 | -0.019 | -0.015 | 3072 |
| b3 | dense | mixed | -0.013 | -0.015 | -0.011 | 3072 |
| dense | window | near | 0.036 | 0.034 | 0.039 | 3072 |
| dense | window | far | 0.131 | 0.128 | 0.134 | 3072 |
| dense | window | mixed | 0.080 | 0.077 | 0.083 | 3072 |
| b3 | linear | near | -0.015 | -0.017 | -0.013 | 3072 |
| b3 | linear | far | -0.018 | -0.019 | -0.015 | 3072 |
| b3 | linear | mixed | -0.014 | -0.016 | -0.012 | 3072 |
| b3 | sparse | near | 0.033 | 0.030 | 0.035 | 3072 |
| b3 | sparse | far | 0.024 | 0.022 | 0.027 | 3072 |
| b3 | sparse | mixed | 0.025 | 0.022 | 0.027 | 3072 |


Accuracy by query distance (mean over K & seeds):

| kind | regime | acc_d1-31 | acc_d32-63 | acc_d64-127 | acc_d128-191 | acc_d192-250 |
|---|---|---|---|---|---|---|
| b3 | far | nan | nan | nan | 0.128 | 0.130 |
| b3 | mixed | 0.125 | 0.148 | 0.125 | 0.126 | 0.130 |
| b3 | near | 0.126 | 0.141 | nan | nan | nan |
| dense | far | nan | nan | nan | 0.146 | 0.145 |
| dense | mixed | 0.131 | 0.162 | 0.125 | 0.151 | 0.145 |
| dense | near | 0.137 | 0.161 | nan | nan | nan |
| linear | far | nan | nan | nan | 0.147 | 0.146 |
| linear | mixed | 0.130 | 0.157 | 0.139 | 0.148 | 0.142 |
| linear | near | 0.136 | 0.159 | nan | nan | nan |
| sparse | far | nan | nan | nan | 0.105 | 0.104 |
| sparse | mixed | 0.111 | 0.102 | 0.107 | 0.103 | 0.103 |
| sparse | near | 0.104 | 0.103 | nan | nan | nan |
| window | far | nan | nan | nan | 0.013 | 0.016 |
| window | mixed | 0.105 | 0.118 | 0.109 | 0.013 | 0.015 |
| window | near | 0.106 | 0.122 | nan | nan | nan |


### B3 pre-registered prediction (written 1977.578198854, before test evaluation)

```json
{
 "near": "b3 ~ window ~ dense (all queries within 63 tokens: the local heads suffice).",
 "far": "window collapses to roughly chance (1/64) since 2-layer reach is 126 < 128; b3 > window clearly via the delta-rule state, but b3 < dense, degrading as K grows (state capacity dh=32 per head per layer).",
 "ordering_expected_far_K16": "dense > b3 > window ~ sparse-or-linear",
 "falsifier": "If b3 far accuracy is within 5 points of window at K=4, the recurrent heads are not storing key-value pairs."
}
```

Observed far-regime query accuracy: K=4 window=0.013, b3=0.214, dense=0.247; K=16 window=0.014, b3=0.058, dense=0.066. Falsifier (b3 within 5 points of window at K=4 far): **not triggered**.


Forward-only sweep (batch 1; untrained timing; learned weights irrelevant to cost). Median ms:

| T | b3 | dense | linear | sparse | window |
|---|---|---|---|---|---|
| 256.000 | 162.270 | 2.040 | 4.360 | 2.400 | 2.350 |
| 1024.000 | 629.490 | 2.340 | 8.630 | 2.700 | 2.310 |
| 4096.000 | 2620.170 | 13.250 | 29.140 | 28.370 | 2.660 |
| 8192.000 | 5358.910 | 20.580 | 57.550 | 105.750 | 4.660 |


Attention state/cache bytes (fp16 equivalents, analytic):

| T | b3 | dense | linear | sparse | window |
|---|---|---|---|---|---|
| 256.000 | 40960.000 | 262144.000 | 16896.000 | 49152.000 | 65536.000 |
| 1024.000 | 40960.000 | 1048576.000 | 16896.000 | 49152.000 | 65536.000 |
| 4096.000 | 40960.000 | 4194304.000 | 16896.000 | 49152.000 | 65536.000 |
| 8192.000 | 40960.000 | 8388608.000 | 16896.000 | 49152.000 | 65536.000 |


## Part C - pretrained KV memory (Qwen2.5-1.5B-Instruct, fp16, greedy)

Exact-match accuracy with 95% paired-bootstrap CI and byte accounting (budget = packed INT4 token-wise bytes):

| method | n | accuracy | ci_lo | ci_hi | mean_kv_bytes | bytes_vs_fp16 | bytes_vs_budget | mean_fp16_evidence_retention |
|---|---|---|---|---|---|---|---|---|
| full_fp16 | 180 | 1.000 | 1.000 | 1.000 | 113396485.689 | 1.000 | 3.556 | 1.000 |
| evict_sink_recent | 180 | 0.333 | 0.267 | 0.406 | 31879122.489 | 0.281 | 1.000 | 0.333 |
| evict_question_aware | 180 | 1.000 | 1.000 | 1.000 | 31879122.489 | 0.281 | 1.000 | 0.964 |
| int4_token | 180 | 0.000 | 0.000 | 0.000 | 31892761.600 | 0.281 | 1.000 | 1.000 |
| int4_k_channel | 180 | 1.000 | 1.000 | 1.000 | 32205316.267 | 0.284 | 1.012 | 1.000 |
| hybrid_fp16_int2 | 180 | 0.000 | 0.000 | 0.000 | 31881004.089 | 0.281 | 1.000 | 0.952 |


Paired differences (A minus B):

| A | B | mean_diff_A_minus_B | ci_lo | ci_hi | ci_excludes_0 | n |
|---|---|---|---|---|---|---|
| evict_sink_recent | full_fp16 | -0.667 | -0.733 | -0.594 | True | 180 |
| evict_question_aware | full_fp16 | 0.000 | 0.000 | 0.000 | False | 180 |
| int4_token | full_fp16 | -1.000 | -1.000 | -1.000 | True | 180 |
| int4_k_channel | full_fp16 | 0.000 | 0.000 | 0.000 | False | 180 |
| hybrid_fp16_int2 | full_fp16 | -1.000 | -1.000 | -1.000 | True | 180 |
| evict_question_aware | evict_sink_recent | 0.667 | 0.594 | 0.733 | True | 180 |
| int4_k_channel | int4_token | 1.000 | 1.000 | 1.000 | True | 180 |
| hybrid_fp16_int2 | int4_token | 0.000 | 0.000 | 0.000 | False | 180 |
| hybrid_fp16_int2 | evict_question_aware | -1.000 | -1.000 | -1.000 | True | 180 |
| hybrid_fp16_int2 | int4_k_channel | -1.000 | -1.000 | -1.000 | True | 180 |


Accuracy by target_tokens:

| target_tokens | evict_question_aware | evict_sink_recent | full_fp16 | hybrid_fp16_int2 | int4_k_channel | int4_token |
|---|---|---|---|---|---|---|
| 2048.000 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 0.000 |
| 4096.000 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 0.000 |


Accuracy by position:

| position | evict_question_aware | evict_sink_recent | full_fp16 | hybrid_fp16_int2 | int4_k_channel | int4_token |
|---|---|---|---|---|---|---|
| end | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| middle | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| start | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |


Accuracy by distractors:

| distractors | evict_question_aware | evict_sink_recent | full_fp16 | hybrid_fp16_int2 | int4_k_channel | int4_token |
|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 0.000 |
| 2.000 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 0.000 |
| 8.000 | 1.000 | 0.333 | 1.000 | 0.000 | 1.000 | 0.000 |


Accuracy vs share of evidence tokens kept at FP16:

| method | evidence_fp16_retention | mean | count |
|---|---|---|---|
| evict_question_aware | 0.900 | 1.000 | 81 |
| evict_question_aware | 1.000 | 1.000 | 99 |
| evict_sink_recent | 0.000 | 0.000 | 120 |
| evict_sink_recent | 1.000 | 1.000 | 60 |
| hybrid_fp16_int2 | 0.900 | 0.000 | 120 |
| hybrid_fp16_int2 | 1.000 | 0.000 | 60 |


Packed encode/decode benchmark (per K or V tensor of one layer; full-cache estimate = x 2 x 28 layers):

| batch | n_tokens | scheme | enc_ms_per_tensor | dec_ms_per_tensor | enc_ms_full_cache_est | dec_ms_full_cache_est | ratio |
|---|---|---|---|---|---|---|---|
| 1 | 2048 | int4_token | 0.491 | 0.297 | 27.519 | 16.648 | 0.281 |
| 1 | 2048 | int4_k_channel | 0.504 | 0.291 | 28.212 | 16.305 | 0.281 |
| 1 | 2048 | int2_token | 0.561 | 0.394 | 31.410 | 22.054 | 0.156 |
| 1 | 2048 | fp16_copy(reference) | 0.033 | 0.033 | nan | nan | 1.000 |
| 1 | 4096 | int4_token | 0.513 | 0.314 | 28.744 | 17.601 | 0.281 |
| 1 | 4096 | int4_k_channel | 0.662 | 0.298 | 37.084 | 16.684 | 0.281 |
| 1 | 4096 | int2_token | 0.617 | 0.401 | 34.559 | 22.433 | 0.156 |
| 1 | 4096 | fp16_copy(reference) | 0.029 | 0.029 | nan | nan | 1.000 |
| 8 | 2048 | int4_token | 1.419 | 0.778 | 79.477 | 43.551 | 0.281 |
| 8 | 2048 | int4_k_channel | 2.332 | 0.796 | 130.595 | 44.575 | 0.281 |
| 8 | 2048 | int2_token | 1.427 | 0.938 | 79.911 | 52.539 | 0.156 |
| 8 | 2048 | fp16_copy(reference) | 0.090 | 0.090 | nan | nan | 1.000 |
| 8 | 4096 | int4_token | 2.730 | 1.446 | 152.853 | 80.982 | 0.281 |
| 8 | 4096 | int4_k_channel | 3.294 | 1.390 | 184.489 | 77.860 | 0.281 |
| 8 | 4096 | int2_token | 2.371 | 1.532 | 132.754 | 85.804 | 0.156 |
| 8 | 4096 | fp16_copy(reference) | 0.167 | 0.167 | nan | nan | 1.000 |


## Figures


## Method notes / limitations (read before interpreting)

- **Part A.** Reference = dense FP32 on the same (fp16-rounded) inputs for L<=4096; for L=8192 the dense matrix is large so the exact tiled FP32 operator serves as reference (labelled in `correctness.csv`). Rows with no admissible key return zeros (torch SDPA may return NaN/zeros depending on backend; both are listed). Tiled attention never forms the LxL matrix in forward-only mode; with autograd every tile's intermediates are saved, so its backward memory is not O(L) (no custom backward kernel is written).
- **Part B.** Single fixed training pool (9 cells x equal counts, generator split `train`), seed controls initialisation and example order. Test is evaluated once per run after the last update; dev curves use the dev file only. Position encoding is fixed sinusoidal (needed so the length sweep runs past 256). `window` is an exact O(L*W) block implementation; `sparse` uses a boolean mask (quadratic memory in the sweep - its theoretical sparsity is not realised). Delta-rule heads use a Python recurrence (slow; latency numbers for `b3` mostly measure that loop, not an optimised kernel). The sweep is forward-only on untrained weights at batch 1.
- **Part C.** Compression is applied after prefilling all but the last prompt token, then the last token is decoded through the edited cache (so the first answer token sees the compressed context). Quantisation is simulated (quantise->dequantise, identical to real unpack of packed codes: tested); bytes come from the packed formula `n*bits/8 + 4 bytes per 64-element group`. Eviction keeps the same number of tokens in every layer but different indices per layer; positions are never renumbered (keys stay post-RoPE; `position_ids` = absolute position, `cache_position` = physical slot). `int4_k_channel` leaves the last (n mod 64) tokens' keys in FP16, so it is slightly above the byte budget (reported in `bytes_vs_budget`). Question-aware importance is a simplified SnapKV (question-span queries, head-averaged, avg-pooled k=7). The hybrid keeps ~14.8% of tokens in FP16 and the rest INT2 so total bytes equal the INT4 budget; nothing is dropped.
