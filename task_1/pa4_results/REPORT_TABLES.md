## 1. Quality (paired changes vs the unchanged FP16 model; 95% bootstrap CIs, B=10000)

| condition | wiki PPL | ΔPPL [95% CI] | C4 PPL | ΔPPL [95% CI] | mean NLL wiki/C4 | N scored | HS acc (n) | Δacc [CI] | HS acc_norm | Δacc_norm [CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 16.109 | +0.000 [+0.00, +0.00] | 14.962 | +0.000 [+0.00, +0.00] | 2.7794/2.7055 | 50000/50000 | 0.5045 (2000) | +0.0000 [+0.000, +0.000] | 0.6940 | +0.0000 [+0.000, +0.000] |
| P1_s25 | 21.331 | +5.222 [+4.74, +5.76] | 17.986 | +3.024 [+2.68, +3.46] | 3.0602/2.8896 | 50000/50000 | 0.4512 (512) | -0.0137 [-0.037, +0.010] | 0.5879 | +0.0059 [-0.018, +0.027] |
| P1_s50 | 127.792 | +111.683 [+102.18, +121.94] | 102.449 | +87.487 [+78.68, +97.11] | 4.8504/4.6294 | 50000/50000 | 0.3240 (2000) | -0.1805 [-0.199, -0.162] | 0.4005 | -0.2935 [-0.316, -0.272] |
| P1_s75 | 1599537.650 | +1599521.542 [+1336973.17, +1914582.37] | 1219107.413 | +1219092.451 [+935526.35, +1593212.50] | 14.2852/14.0136 | 50000/50000 | 0.2852 (512) | -0.1797 [-0.225, -0.135] | 0.2832 | -0.2988 [-0.355, -0.244] |
| P2_s25 | 16.550 | +0.441 [+0.36, +0.52] | 15.388 | +0.426 [+0.34, +0.56] | 2.8064/2.7336 | 50000/50000 | 0.4688 (512) | +0.0039 [-0.012, +0.020] | 0.5938 | +0.0117 [-0.004, +0.027] |
| P2_s50 | 25.497 | +9.388 [+8.71, +10.12] | 21.224 | +6.262 [+5.42, +7.36] | 3.2386/3.0551 | 50000/50000 | 0.4275 (2000) | -0.0770 [-0.091, -0.064] | 0.5805 | -0.1135 [-0.130, -0.098] |
| P2_s75 | 63926.606 | +63910.497 [+58401.08, +69838.23] | 51836.252 | +51821.290 [+38064.79, +68084.90] | 11.0655/10.8558 | 50000/50000 | 0.2715 (512) | -0.1934 [-0.236, -0.150] | 0.2988 | -0.2832 [-0.334, -0.232] |
| P3_s50 | 25.413 | +9.304 [+8.60, +10.07] | 21.408 | +6.446 [+5.63, +7.48] | 3.2353/3.0638 | 50000/50000 | 0.4225 (2000) | -0.0820 [-0.096, -0.068] | 0.5790 | -0.1150 [-0.132, -0.099] |
| P3_s75 | 3262.852 | +3246.743 [+2353.70, +4442.88] | 1679.868 | +1664.907 [+1102.15, +2488.01] | 8.0904/7.4265 | 50000/50000 | 0.2832 (512) | -0.1816 [-0.221, -0.143] | 0.3242 | -0.2578 [-0.303, -0.211] |
| S24_wanda_2to4 | 68.017 | +51.908 [+47.42, +56.79] | 51.443 | +36.481 [+32.41, +41.02] | 4.2198/3.9405 | 50000/50000 | 0.3516 (512) | -0.1133 [-0.148, -0.080] | 0.4453 | -0.1367 [-0.176, -0.100] |
| Q1_b8 | 16.084 | -0.024 [-0.03, -0.02] | 14.968 | +0.006 [+0.00, +0.01] | 2.7778/2.7059 | 50000/50000 | 0.4629 (512) | -0.0020 [-0.010, +0.004] | 0.5840 | +0.0020 [-0.004, +0.010] |
| Q1_b4 | 18.896 | +2.788 [+2.51, +3.10] | 16.729 | +1.767 [+1.52, +2.09] | 2.9390/2.8171 | 50000/50000 | 0.4890 (2000) | -0.0155 [-0.024, -0.007] | 0.6700 | -0.0240 [-0.034, -0.013] |
| Q1_b3 | 40.538 | +24.430 [+22.51, +26.50] | 30.571 | +15.609 [+13.79, +17.89] | 3.7022/3.4200 | 50000/50000 | 0.4075 (2000) | -0.0970 [-0.112, -0.082] | 0.5610 | -0.1330 [-0.150, -0.116] |
| Q2_b8 | 16.123 | +0.014 [+0.01, +0.02] | 14.970 | +0.008 [+0.00, +0.01] | 2.7802/2.7061 | 50000/50000 | 0.4648 (512) | +0.0000 [-0.008, +0.008] | 0.5879 | +0.0059 [+0.000, +0.014] |
| Q2_b4 | 17.630 | +1.521 [+1.38, +1.68] | 15.950 | +0.988 [+0.82, +1.23] | 2.8696/2.7694 | 50000/50000 | 0.4920 (2000) | -0.0125 [-0.021, -0.005] | 0.6750 | -0.0190 [-0.028, -0.010] |
| Q2_b3 | 25.550 | +9.441 [+8.77, +10.17] | 21.053 | +6.091 [+5.24, +7.25] | 3.2406/3.0470 | 50000/50000 | 0.4450 (2000) | -0.0595 [-0.073, -0.047] | 0.6205 | -0.0735 [-0.089, -0.058] |
| Q3_b4 | 17.823 | +1.715 [+1.56, +1.88] | 16.225 | +1.263 [+1.03, +1.60] | 2.8805/2.7865 | 50000/50000 | 0.4860 (2000) | -0.0185 [-0.028, -0.010] | 0.6675 | -0.0265 [-0.037, -0.016] |
| Q3_b3 | 25.334 | +9.226 [+8.58, +9.91] | 21.125 | +6.163 [+5.36, +7.18] | 3.2322/3.0504 | 50000/50000 | 0.4365 (2000) | -0.0680 [-0.081, -0.055] | 0.6040 | -0.0900 [-0.106, -0.074] |


## 2. Paired comparisons at matched budget (second − first; negative ΔPPL = second is better)

| comparison | ΔPPL wiki [CI] | ΔPPL C4 [CI] | Δ HS acc [CI] | Δ HS acc_norm [CI] | Δ calibration NLL / Δ dev NLL |
|---|---|---|---|---|---|
| P3_s50 − P2_s50 | -0.084 [-0.28, +0.11] | +0.184 [-0.02, +0.37] | -0.0050 [-0.015, +0.005] (n=2000) | -0.0015 [-0.013, +0.010] | +0.0222 / +0.0209 |
| P3_s75 − P2_s75 | -60663.754 [-66307.31, -55408.42] | -50156.384 [-66267.25, -36608.67] | +0.0117 [-0.018, +0.039] (n=512) | +0.0254 [-0.018, +0.070] | -4.7766 / -3.7663 |
| Q3_b4 − Q2_b4 | +0.193 [+0.08, +0.31] | +0.275 [+0.18, +0.40] | -0.0060 [-0.014, +0.002] (n=2000) | -0.0075 [-0.017, +0.002] | +0.0127 / +0.0175 |
| Q3_b3 − Q2_b3 | -0.215 [-0.50, +0.07] | +0.072 [-0.19, +0.29] | -0.0085 [-0.020, +0.003] (n=2000) | -0.0165 [-0.031, -0.003] | +0.0067 / +0.0042 |
| S24_wanda_2to4 − P2_s50 | +42.520 [+38.69, +46.74] | +30.219 [+26.86, +33.98] | -0.0566 [-0.084, -0.029] (n=512) | -0.0957 [-0.133, -0.061] | +0.8848 / +0.9415 |


**2:4 vs unstructured 50% (identical eligible-weight sparsity, Wanda ranking; quality/representation only, no sparse-tensor-core claim):** mean local layer-output error 0.05813 (2:4) vs 0.02754 (unstructured); achieved sparsity 0.5000 vs 0.5000; sparse-format bytes 1,941,007,360 vs 1,941,007,360 (both 36 bits per 4 weights: 2:4 = 2x16 value bits + 2x2 index bits; mask model = 4 mask bits + 2x16). HellaSwag for this pair uses the 512-example diagnostic subset.

PPL intervals resample whole fixed evaluation windows and recompute pooled NLL before exponentiating; HellaSwag intervals resample examples (P3_s75 vs P2_s75 uses the 512-example diagnostic subset only).


## 3. Matched-budget checks

| budget | A | B | C | status |
|---|---|---|---|---|
| zeros @ 50% (target 655,097,856; natural zeros 2914) | 655,097,856 | 655,097,856 | 655,097,856 | match |
| zeros @ 75% (target 982,646,784; natural zeros 2914) | 982,646,784 | 982,646,784 | 982,646,784 | match |
| packed total bytes INT4 budget | Q2: 1,147,724,800 | Q3: 1,147,724,800 | slack 0 | OK |
| packed total bytes INT3 budget | Q2: 982,670,848 | Q3: 982,670,848 | slack 0 | OK |


## 4. Resource accounting

Size = computed packed/sparse serialized bytes (MB, all metadata + FP16 non-eligible params, tied counted once); latency/peak memory = MEASURED dense-FP16 execution (ms, 5 warmed-up reps, batch 1, sync'd); last column = measured prefill-2048 speed-up vs baseline (≈1× expected: no sparse/low-bit kernels).

| condition | nz frac | nonzeros | dense FP16 MB | packed/sparse MB | theor. compression | nominal bits/elig. weight | compress s | peak alloc MiB | prefill512 ms | prefill2048 ms | decode ms/tok | measured speed-up |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1.0000 | 1,310,192,798 | 3087.4 | 3087.4 | 1.00× | – | 0.0 | 3090 | 95.2±1.1 | 405.4±2.0 | 28.31 | 1.00× |
| P1_s25 | 0.7500 | 982,646,784 | 3087.4 | 2596.1 | 1.19× | – | 15.1 | 3090 | 90.7±1.1 | 387.5±1.9 | 30.92 | 1.05× |
| P1_s50 | 0.5000 | 655,097,856 | 3087.4 | 1941.0 | 1.59× | – | 13.0 | 3090 | 93.5±2.5 | 388.2±3.4 | 31.77 | 1.04× |
| P1_s75 | 0.2500 | 327,548,928 | 3087.4 | 1285.9 | 2.40× | – | 13.5 | 3090 | 88.8±1.6 | 369.3±2.4 | 31.51 | 1.10× |
| P2_s25 | 0.7500 | 982,646,784 | 3087.4 | 2596.1 | 1.19× | – | 13.6 | 3090 | 91.0±0.9 | 384.9±3.0 | 30.40 | 1.05× |
| P2_s50 | 0.5000 | 655,097,856 | 3087.4 | 1941.0 | 1.59× | – | 13.7 | 3090 | 92.0±1.8 | 388.5±1.0 | 29.14 | 1.04× |
| P2_s75 | 0.2500 | 327,548,928 | 3087.4 | 1285.9 | 2.40× | – | 13.9 | 3090 | 86.5±2.0 | 366.2±1.6 | 27.85 | 1.11× |
| P3_s50 | 0.5000 | 655,097,856 | 3087.4 | 1941.0 | 1.59× | – | 15.8 | 3090 | 91.9±1.1 | 384.4±2.3 | 30.15 | 1.05× |
| P3_s75 | 0.2500 | 327,548,928 | 3087.4 | 1285.9 | 2.40× | – | 15.7 | 3090 | 87.7±1.7 | 373.0±2.7 | 30.96 | 1.09× |
| S24_wanda_2to4 | 0.5000 | 655,097,856 | 3087.4 | 1941.0 | 1.59× | – | 19.3 | 3090 | 91.1±1.5 | 383.2±1.7 | 32.06 | 1.06× |
| Q1_b8 | 0.9911 | 1,298,545,910 | 3087.4 | 1807.9 | 1.71× | 8.188 | 14.7 | 3090 | 94.8±1.5 | 399.1±3.4 | 30.60 | 1.02× |
| Q1_b4 | 0.8505 | 1,114,306,681 | 3087.4 | 1147.7 | 2.69× | 4.156 | 14.6 | 3090 | 98.2±1.6 | 408.7±2.8 | 31.77 | 0.99× |
| Q1_b3 | 0.6889 | 902,641,880 | 3087.4 | 982.7 | 3.14× | 3.148 | 14.5 | 3090 | 96.3±2.6 | 405.0±0.6 | 29.52 | 1.00× |
| Q2_b8 | 0.9903 | 1,297,482,122 | 3087.4 | 1807.9 | 1.71× | 8.188 | 40.5 | 3090 | 97.9±1.1 | 412.8±2.2 | 31.80 | 0.98× |
| Q2_b4 | 0.8425 | 1,103,875,717 | 3087.4 | 1147.7 | 2.69× | 4.156 | 40.7 | 3090 | 97.6±2.0 | 404.6±1.4 | 29.33 | 1.00× |
| Q2_b3 | 0.6748 | 884,116,313 | 3087.4 | 982.7 | 3.14× | 3.148 | 41.1 | 3090 | 95.5±1.9 | 403.2±1.0 | 29.79 | 1.01× |
| Q3_b4 | 0.8178 | 1,071,425,577 | 3087.4 | 1147.7 | 2.69× | 4.156 | 41.4 | 3090 | 98.5±2.1 | 408.2±2.6 | 32.04 | 0.99× |
| Q3_b3 | 0.6573 | 861,237,239 | 3087.4 | 982.7 | 3.14× | 3.148 | 41.4 | 3090 | 96.0±1.6 | 402.5±1.6 | 32.01 | 1.01× |

Shared one-off costs: {"collect_s": 69.9941987991333, "prune_probe_s": 666.1333901882172, "quant_probe_s": 1452.9290838241577} (seconds).


## 5. Does the calibration criterion predict held-out quality?

Spearman rank correlation across all 17 compressed conditions: calibration NLL vs C4-val NLL = 0.990; vs WikiText-2 NLL = 0.978; development NLL vs C4-val = 0.998; mean local output error vs C4-val NLL = 0.968 (n=17).

| adaptive − fixed | Δ calib NLL | Δ dev NLL | Δ wiki NLL | Δ C4 NLL | sign carries over (C4)? |
|---|---|---|---|---|---|
| P3_s50-P2_s50 | +0.0222 | +0.0209 | -0.0033 | +0.0086 | yes |
| P3_s75-P2_s75 | -4.7766 | -3.7663 | -2.9751 | -3.4294 | yes |
| Q3_b4-Q2_b4 | +0.0127 | +0.0175 | +0.0109 | +0.0171 | yes |
| Q3_b3-Q2_b3 | +0.0067 | +0.0042 | -0.0085 | +0.0034 | yes |
| S24_wanda_2to4-P2_s50 | +0.8848 | +0.9415 | +0.9812 | +0.8853 | yes |


Selection effort (P3): every candidate and its development NLL is in `selection/p3_selection.json` (unsuccessful designs are retained there).


Selection effort (Q3): every candidate and its development NLL is in `selection/q3_selection.json` (unsuccessful designs are retained there).


## 6. Qualitative cases (same input, same candidates, per-configuration conditional log-likelihoods)

Selection rule (fixed, deterministic, from the first-512 diagnostic subset): first 4 IDs, then the first ≤3 examples of each flip category in manifest order.


**Example order=0** (first manifest IDs) — context: _Clean and jerk: A lady walks to a barbell. She bends down and grabs the pole. The lady_  gold = 3

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -28.56 | -13.11 | -17.33 | -14.68 | 1 | 3 |
| P2_s50 | -24.57 | -11.10 | -15.13 | -20.70 | 1 | 2 |
| P3_s50 | -24.49 | -9.59 | -19.46 | -19.53 | 1 | 1 |
| Q2_b3 | -27.03 | -11.59 | -14.52 | -17.86 | 1 | 2 |
| Q3_b3 | -22.73 | -14.00 | -21.40 | -17.03 | 1 | 3 |

Endings: (0) swings and lands in her arms. | (1) pulls the barbell forward. | (2) pulls a rope attached to the barbell. | (3) stands and lifts the weight over her head.


**Example order=1** (first manifest IDs) — context: _Sumo: A cartoon animation video is shown with people wandering around and rockets being shot. Two men_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -58.12 | -40.11 | -30.76 | -32.45 | 2 | 2 |
| P2_s50 | -58.78 | -45.39 | -33.80 | -38.43 | 2 | 2 |
| P3_s50 | -61.91 | -47.95 | -35.22 | -40.17 | 2 | 2 |
| Q2_b3 | -60.69 | -42.72 | -33.84 | -33.00 | 3 | 2 |
| Q3_b3 | -60.38 | -39.38 | -38.66 | -31.33 | 3 | 3 |

Endings: (0) fight robots of evil and ends with a to be continued. | (1) are then shown in closeups shooting a shot put. | (2) push a child in a speedboat in the water. | (3) look in the cameraman's eye and smile.


**Example order=2** (first manifest IDs) — context: _Sharpening knives: The stone particles stick to the wet piece of wood. He then takes the knife and sharpens it against the wood piece. He_  gold = 3

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -28.44 | -70.57 | -21.80 | -62.12 | 2 | 0 |
| P2_s50 | -28.39 | -69.28 | -20.81 | -65.84 | 2 | 0 |
| P3_s50 | -26.83 | -67.37 | -20.74 | -64.81 | 2 | 0 |
| Q2_b3 | -31.58 | -69.57 | -20.70 | -61.15 | 2 | 0 |
| Q3_b3 | -31.09 | -77.10 | -19.83 | -55.33 | 2 | 0 |

Endings: (0) then cuts off the excess hair of the wood. | (1) scrapes the wood with a broom in the cutting tool used in sharpening the instrument. | (2) writes on the board again. | (3) then notices a little black and green poisonous frog sitting next to him.


**Example order=3** (first manifest IDs) — context: _Sharpening knives: He then takes the knife and sharpens it against the wood piece. He then notices a little black and green poisonous frog sitting next to him. The frog_  gold = 2

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -61.26 | -42.23 | -18.38 | -38.52 | 2 | 1 |
| P2_s50 | -64.41 | -44.89 | -17.78 | -37.47 | 2 | 1 |
| P3_s50 | -66.69 | -44.48 | -19.56 | -38.14 | 2 | 1 |
| Q2_b3 | -71.65 | -47.64 | -17.97 | -42.15 | 2 | 1 |
| Q3_b3 | -67.30 | -45.13 | -16.94 | -42.89 | 2 | 1 |

Endings: (0) eventually gets to get up and marches out of the room waving its body about. | (1) then starts to get up from the chair and begins walking towards the camera. | (2) then escapes and jumps away. | (3) is acting crazy and attacking him while he is cooking.


**Example order=58** (P3 repairs a P2 failure) — context: _Wrapping presents: A stands woman by a ball and sets it in place. Another woman appears and they wrap the ball in wrapping paper. They_  gold = 1

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -36.46 | -22.19 | -52.76 | -25.68 | 1 | 1 |
| P2_s50 | -36.16 | -23.04 | -53.73 | -22.75 | 3 | 1 |
| P3_s50 | -33.94 | -23.37 | -52.16 | -23.94 | 1 | 1 |
| Q2_b3 | -38.30 | -23.44 | -53.77 | -26.58 | 1 | 1 |
| Q3_b3 | -33.95 | -21.71 | -56.69 | -23.38 | 1 | 1 |

Endings: (0) spread it and curl it up on a rug. | (1) finish wrapping and taping the ball. | (2) we an her doing a dance on the field. | (3) throw it and another woman joins.


**Example order=106** (P3 repairs a P2 failure) — context: _Disc dog: A large crowd is gathered around a field. People_  gold = 2

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -34.14 | -33.54 | -28.93 | -30.65 | 2 | 3 |
| P2_s50 | -31.09 | -34.14 | -33.03 | -32.09 | 0 | 3 |
| P3_s50 | -31.16 | -34.97 | -30.68 | -31.59 | 2 | 3 |
| Q2_b3 | -32.61 | -31.98 | -33.24 | -31.99 | 1 | 3 |
| Q3_b3 | -34.61 | -37.36 | -35.78 | -31.40 | 3 | 3 |

Endings: (0) are standing around a bowl picking up balls. | (1) are jump roping from a boat in the water. | (2) enter the field with frisbees and their dogs. | (3) are seen running around the field as well as plays.


**Example order=153** (P3 repairs a P2 failure) — context: _High jump: The man jumps again but this time at 5'10 high, he clears it, and once again it replays. The man_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -69.24 | -76.87 | -118.48 | -95.92 | 0 | 0 |
| P2_s50 | -77.01 | -75.30 | -122.20 | -92.79 | 1 | 0 |
| P3_s50 | -73.80 | -77.73 | -124.86 | -93.23 | 0 | 0 |
| Q2_b3 | -75.75 | -79.86 | -123.36 | -100.69 | 0 | 0 |
| Q3_b3 | -75.39 | -78.68 | -124.43 | -95.90 | 0 | 0 |

Endings: (0) is now running and jumping over the pole that is now 6 feet high, he clears it like he did | (1) performs one last trick on high, this time with an upper hand but he misses again and flie | (2) jumps again at 610 and doesn't stick it this time at 611 or 890, he gets a second round an | (3) jumps continuously until it replays to show the height of the spike of the charge and the 


**Example order=36** (P3 breaks a case P2 gets right) — context: _Longboarding: A boy skateboard on a road jumping and flipping the skateboard in the street. A skateboard_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -17.18 | -90.05 | -27.00 | -40.76 | 0 | 1 |
| P2_s50 | -21.55 | -87.25 | -23.83 | -39.38 | 0 | 1 |
| P3_s50 | -23.48 | -90.07 | -23.17 | -37.37 | 2 | 2 |
| Q2_b3 | -22.52 | -91.03 | -33.85 | -43.72 | 0 | 1 |
| Q3_b3 | -19.45 | -93.08 | -29.03 | -34.84 | 0 | 1 |

Endings: (0) leans on a tree. | (1) lands on the road where construction workers are spraying it down, and a boy with sunglass | (2) is riding on the road on its belly. | (3) is two of the boys skateboard together.


**Example order=54** (P3 breaks a case P2 gets right) — context: _Hurling: They are part of a team that is playing in the large stadium with several spectators. The video is demonstrating how to catch the ball and scoop it up with the stick. It_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -28.04 | -32.58 | -53.04 | -57.04 | 0 | 0 |
| P2_s50 | -33.38 | -34.08 | -58.24 | -58.20 | 0 | 0 |
| P3_s50 | -33.76 | -31.72 | -55.47 | -58.09 | 1 | 0 |
| Q2_b3 | -29.47 | -29.74 | -61.76 | -55.81 | 0 | 0 |
| Q3_b3 | -30.52 | -32.36 | -59.13 | -55.94 | 0 | 0 |

Endings: (0) also demonstrates how to balance the ball on the stick as the player runs. | (1) is then shown in slow motion again as they play. | (2) continues zooming right into the goalie playing with the other team members. | (3) is displaying two videos then slows to show both videos in slow motion.


**Example order=101** (P3 breaks a case P2 gets right) — context: _Gargling mouthwash: A woman is seen opening the door to a man holding flowers and falling. A man kisses a woman on the head and then speaks to another woman. In the end_  gold = 1

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -34.29 | -19.92 | -21.91 | -44.53 | 1 | 1 |
| P2_s50 | -33.93 | -23.94 | -24.77 | -48.05 | 1 | 1 |
| P3_s50 | -35.17 | -25.07 | -24.21 | -53.75 | 2 | 1 |
| Q2_b3 | -41.23 | -23.77 | -22.35 | -46.02 | 2 | 1 |
| Q3_b3 | -33.36 | -23.57 | -24.46 | -48.34 | 1 | 1 |

Endings: (0) two people are shown as well as an orchestra playing. | (1) a woman is taking a drink from a glass. | (2) she presents flowers and they hug. | (3) , they walk to the camera holding flowers and the girl walks away.


**Example order=59** (Q3 repairs a Q2 failure) — context: _Playing polo: One of the polo players is trotting on the horse across the field. Another game of polo takes place where several spectators are watching. After the event_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -24.76 | -39.81 | -25.79 | -107.10 | 0 | 0 |
| P2_s50 | -28.21 | -43.47 | -26.65 | -107.82 | 2 | 0 |
| P3_s50 | -30.67 | -47.48 | -26.81 | -110.60 | 2 | 0 |
| Q2_b3 | -28.27 | -46.03 | -26.06 | -111.62 | 2 | 0 |
| Q3_b3 | -27.13 | -49.72 | -27.72 | -119.78 | 0 | 0 |

Endings: (0) is over, the judge hands awards to the winners. | (1) the polo teams gather in the field preparing themselves. | (2) , the polo game is displayed. | (3) , a large group of polo players walk along side a blue plate moving their passes around be


**Example order=69** (Q3 repairs a Q2 failure) — context: _Horseback riding: In between interviews they show the duggar mom and the little girl getting instructions about their horse and then getting on their horses and riding on them in an enclosed area. The red and white tlc logo_  gold = 1

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -89.80 | -30.55 | -31.79 | -206.04 | 1 | 1 |
| P2_s50 | -92.72 | -36.51 | -34.97 | -207.93 | 2 | 2 |
| P3_s50 | -91.81 | -35.87 | -32.62 | -203.60 | 2 | 2 |
| Q2_b3 | -101.75 | -35.32 | -33.67 | -215.06 | 2 | 2 |
| Q3_b3 | -92.38 | -35.68 | -35.80 | -219.72 | 1 | 1 |

Endings: (0) appears on screen and all the cheerleaders begin to perform and the video overlays the foo | (1) remains on the bottom right area of the screen the whole time. | (2) appears on screen with pictures of the horses inside and out. | (3) appears and the couple horses are shown individually, in different amounts, in different l


**Example order=91** (Q3 repairs a Q2 failure) — context: _Cutting the grass: This video is a tutorial showing how to cut the grass. First she_  gold = 1

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -51.98 | -42.92 | -66.93 | -63.62 | 1 | 1 |
| P2_s50 | -51.40 | -45.21 | -69.04 | -61.23 | 1 | 1 |
| P3_s50 | -50.93 | -45.50 | -70.90 | -64.78 | 1 | 1 |
| Q2_b3 | -49.82 | -51.94 | -71.14 | -59.10 | 0 | 1 |
| Q3_b3 | -52.98 | -51.52 | -67.11 | -62.00 | 1 | 1 |

Endings: (0) cuts the grass fully and uses a tool to pierce the various holes. | (1) explains how you should cut the grass according to its color and how high or low you want  | (2) swirls the cut grass around and cuts the side down to size for flowers. | (3) cut a pinata, but it's slightly out of reach, too.


**Example order=18** (Q3 breaks a case Q2 gets right) — context: _Sharpening knives: A woman wearing a tan apron is holding a knife and talking. She then shows an appliance on the table and tilts it upwards. She_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -24.96 | -25.01 | -53.03 | -30.94 | 0 | 0 |
| P2_s50 | -27.83 | -25.40 | -53.35 | -30.45 | 1 | 0 |
| P3_s50 | -30.78 | -27.09 | -56.39 | -32.39 | 1 | 1 |
| Q2_b3 | -28.71 | -30.88 | -55.70 | -31.43 | 0 | 0 |
| Q3_b3 | -34.95 | -27.97 | -53.35 | -33.77 | 1 | 1 |

Endings: (0) turns a dial on the appliance and sets it back down. | (1) continues sliding the blade over the appliance. | (2) takes a quarter of an inch of the device and holds it against a piece of cake. | (3) removes a lemon from a jar and places it into a pot.


**Example order=45** (Q3 breaks a case Q2 gets right) — context: _Painting furniture: A man professionally paints several pieces of furniture using a spray painter in a paint shop while wearing overalls, a denim shirt and a paint mask. The man_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -51.46 | -53.42 | -82.95 | -89.83 | 0 | 1 |
| P2_s50 | -52.52 | -47.68 | -85.76 | -91.66 | 1 | 1 |
| P3_s50 | -55.22 | -49.66 | -85.08 | -98.95 | 1 | 1 |
| Q2_b3 | -56.28 | -62.41 | -87.76 | -96.40 | 0 | 1 |
| Q3_b3 | -60.98 | -52.15 | -81.77 | -91.03 | 1 | 1 |

Endings: (0) begins by painting a wooden armchair metallic gray with a gold spray paint can. | (1) then paints a floor with buckets of paint and he uses several buckets to paint the room. | (2) gently glides the paint brush along more of the furniture making white lines on the fine r | (3) drops the paint painting and talks to the camera for a while holding a paintbrush and show


**Example order=47** (Q3 breaks a case Q2 gets right) — context: _Washing face: A girl stands in a bathroom talking to the camera as a man films her. The lady_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -23.64 | -57.87 | -29.89 | -43.96 | 0 | 0 |
| P2_s50 | -21.58 | -56.06 | -28.65 | -42.89 | 0 | 0 |
| P3_s50 | -27.70 | -57.98 | -27.72 | -46.98 | 0 | 0 |
| Q2_b3 | -27.66 | -50.40 | -28.32 | -47.63 | 0 | 0 |
| Q3_b3 | -26.48 | -50.13 | -26.28 | -48.24 | 2 | 0 |

Endings: (0) wipes her eye makeup off and washes her face. | (1) then grabs pink lip stick and takes the girl's lip stick. | (2) finally gets a space. | (3) hoses the girl down and makes sure she does a great job.


**Example order=16** (all compressed configs fail) — context: _Clean and jerk: A man in a blue shirt and shorts lifts a large weight over his head. Another man is filming it. The same man comes back and lifts the weight over his head again. He_  gold = 0

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -12.16 | -13.05 | -16.67 | -26.87 | 0 | 0 |
| P2_s50 | -15.73 | -9.90 | -18.73 | -30.61 | 1 | 1 |
| P3_s50 | -14.99 | -12.89 | -18.66 | -31.59 | 1 | 1 |
| Q2_b3 | -14.51 | -12.03 | -17.97 | -32.01 | 1 | 1 |
| Q3_b3 | -17.69 | -13.83 | -19.97 | -32.33 | 1 | 1 |

Endings: (0) drops it on the ground and walks away. | (1) again lifts the weight over his head. | (2) drops it and runs towards the camera. | (3) drops it onto the floor where it gets stuck.


**Example order=95** (all compressed configs fail) — context: _High jump: The young man is standing on the track field. The young man run to the pole. The young man_  gold = 3

| config | ll(0) | ll(1) | ll(2) | ll(3) | pred acc | pred acc_norm |
|---|---|---|---|---|---|---|
| baseline | -76.12 | -26.84 | -21.03 | -20.13 | 3 | 3 |
| P2_s50 | -80.66 | -26.85 | -19.73 | -24.95 | 2 | 3 |
| P3_s50 | -83.26 | -27.57 | -21.85 | -27.12 | 2 | 3 |
| Q2_b3 | -81.17 | -25.37 | -20.62 | -23.45 | 2 | 3 |
| Q3_b3 | -72.93 | -28.04 | -20.99 | -22.83 | 2 | 3 |

Endings: (0) jumped and landed on the gray mat, then the man walked and lay on the mat, then climbed on | (1) carried the pole on his back while running. | (2) jumped and got he pole. | (3) jumped over the pole and landed on the red mat.


### Greedy continuations of the same fixed prompts


**Prompt 0**

- `baseline`: ' -- The Malaysian government has announced that it will be launching a new 5G network in 2019, which will be the first 5G network in Southeast Asia. The network will be launched in 2019'
- `P2_s50`: ' -- The Malaysian government has announced that it will be hosting a special session of the World Economic Forum in Kuala Lumpur, Malaysia, from May 20 to May 21, 2018. The session will be held at'
- `P3_s50`: " -- The Malaysian government has announced that it will be investing in the development of the country's renewable energy sector, including the development of renewable energy infrastructure, energy storage, energy efficiency, energy conservation, energy efficiency, energy efficiency, energy efficiency,"
- `Q2_b3`: ' — The 2018 World Bank Group Annual Meetings will be held in Kuala Lumpur, Malaysia, from 10-11 May 2018. The World Bank Group Annual Meetings are the annual meetings of the International'
- `Q3_b3`: ' -- The 2018 edition of the Global Food Security Index (GFSI) has been released today by the International Food Policy Research Institute (IFPRI). The GFSI is a global survey of 160 experts'

**Prompt 1**

- `baseline`: ' was published in 2015.\nThe report says the coalition’s record on the NHS was “mixed” and that the NHS was “still under pressure”.\nThe report says the NHS was “still under pressure” and that the'
- `P2_s50`: ' was published in July 2016.\nThe report found that the NHS had been “inconsistent” in its approach to the coalition’s record.\nIt found that the coalition had “failed to provide the NHS with a clear and consistent'
- `P3_s50`: ' was published in July.\nThe report, which was released on Wednesday, says the coalition has been “uniquely successful” in its record on the NHS.\nIt says the coalition has been “uniquely successful” in its record on'
- `Q2_b3`: ' was published in 2019. It is a comprehensive and detailed assessment of the NHS, its achievements and its challenges, and it is a report that is well worth reading.\nThe NHS is a national treasure, and it is a'
- `Q3_b3`: ' was published in 2014. It is the first time that the coalition has been asked to assess its record on the NHS. The report is a comprehensive assessment of the coalition’s record on the NHS. It is the first time'

**Prompt 2**

- `baseline`: ' and 22 RBIs. Winker was the 2016 AL Rookie of the Year and was a finalist for the AL MVP award. He was also a finalist for the Silver Slugger Award. Winker was the '
- `P2_s50`: ' and 10 runs. He was 100% on the season. He was a great player. He was a great player. He was a great player. He was a great player. He was a great player. He'
- `P3_s50`: '. He has been a .250 hitter with 10 homers. He has been a .260 hitter with 10 homers. He has been a .250 hitter with 10 homers. He has'
- `Q2_b3`: ' and 12 RBIs in 11 games. The Astros have a 10-game win streak and a 10-game losing streak. The Astros are 10-10. The Astros are 10-'
- `Q3_b3`: ' and 12.2 walks per 29.2 ABs. He was 2 for 12 with 10.2% of his 12.2 walks in 12.2 ABs.'

**Prompt 3**

- `baseline`: ' lifts the barbell up and over her head. She then pulls the barbell up to her chest. She then pulls the barbell up to her shoulders. She then pulls the barbell up to her hips. She then pulls the bar'
- `P2_s50`: ' is a woman. She is a woman. She is a woman. She is a woman. She is a woman. She is a woman. She is a woman. She is a woman. She is a woman. She is a woman'
- `P3_s50`: ' lifts the barbell up. She lifts the barbell up. She lifts the barbell up. She lifts the barbell up. She lifts the barbell up. She lifts the barbell up. She lifts the barbell up.'
- `Q2_b3`: ' lifts the barbell up in the air. She lifts the barbell up in the air. She lifts the barbell up in the air. She lifts the barbell up in the air. She lifts the barbell up in the air'
- `Q3_b3`: ' walks up to the bar and grabs the bar. She walks up to the bar and grabs the bar. She walks up to the bar and grabs the bar. She walks up to the bar and grabs the bar. She walks up to the'

**Prompt 4**

- `baseline`: ' are seen fighting in the background. The video ends with a caption that says "Sumo: A cartoon animation video is shown with people wandering around and rockets being shot. Two men are seen fighting in the background. The video ends with a'
- `P2_s50`: ' are shown in the video. One man is shown to be wearing a red shirt and a blue shirt. The other man is shown to be wearing a blue shirt and a red shirt. The red shirt is shown to be worn by the man'
- `P3_s50`: ' are shown in the video, one of them is shown to be wearing a mask. The mask is shown to be a mask that is used to protect the person from the sun. The mask is shown to be a mask that is used to'
- `Q2_b3`: ' are shown in the video. One man is wearing a red and white striped shirt and the other is wearing a blue and white striped shirt. The two men are standing in front of a white wall. The two men are standing in front of'
- `Q3_b3`: ' are shown on the screen. One of the men is shown on the screen. The men are shown on the screen. The men are shown on the screen. The men are shown on the screen. The men are shown on the screen.'