# PA4 Task 3 - policy distillation and speculative decoding: results

_quick/smoke-test settings: False_  (a quick run is NOT a result)

## Environment
- **python**: 3.13.16
- **platform**: Linux-6.18.55+-x86_64-with-glibc2.39
- **torch**: 2.11.0+cu130
- **transformers**: 4.57.1
- **cuda_available**: True
- **torch_cuda**: 13.0
- **device**: Tesla T4
- **model_dtype**: torch.float16
- **attention_backend**: sdpa
- **reference_seed**: 6304
- **huggingface_hub**: 0.36.2
- **peft**: 0.17.1
- **eos_ids**: [151645, 151643]
- **checkpoints_dir**: /kaggle/working/pa4_distill_spec/outputs/checkpoints
- **HF commit SHAs**: c4=1588ec454e, wikitext=b08601e043, hellaswag=218ec52e09, gsm8k=740312add8, model_base=8faed761d4, model_target=989aa7980e, model_draft=7ae557604a
- **fixed settings**: {"quick": false, "ref_seed": 6304, "seeds": [6304, 6305], "quota_math": 30000, "quota_short": 10000, "cap_math": 192, "cap_short": 32, "temperature": 1.0, "top_p": 1.0, "update_tokens": 256, "lr": 0.0003, "weight_decay": 0.01, "clip": 1.0, "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"], "gammas": [2, 4], "bench_new_tokens": 64, "bench_reps": 2, "n_diag_math": 24, "qa_cap_math": 512, "qa_cap_short": 32, "n_test_math": 60, "n_test_short": 60, "toy_n": 100000, "toy_alpha": 0.01, "n_boot": 2000, "bank_cap": 192, "bank_bins": [[1, 16, 8], [17, 32, 8], [33, 64, 16], [65, 192, 16]], "cost_lengths": [32, 128, 512], "cost_reps": 40}


## 1. Sampler correctness
### Toy Markov chi-square (exact joint vs empirical)
| test | gamma | n | chi2 | dof | p_value | min_expected | acc/examined |
|---|---|---|---|---|---|---|---|
| primary_correct_g2 | 2 | 100000 | 15.7645 | 26 | 0.9417 | 49.2521 | 0.7200 |
| negative_control_residual_is_p_g2 | 2 | 100000 | 8696.4113 | 26 | 0.0000 | 49.2521 | 0.7199 |
| target_only_reference | 2 | 100000 | 16.2795 | 26 | 0.9292 | 49.2521 | nan |
| one_token_rounds_g1 | 1 | 50000 | 23.3534 | 26 | 0.6129 | 24.6260 | 0.7398 |
| gamma_gt_remaining_g4 | 4 | 50000 | 17.8594 | 26 | 0.8808 | 24.6260 | 0.7205 |
| fully_accepted_draft_eq_target_g2 | 2 | 50000 | 30.7536 | 26 | 0.2376 | 24.6260 | 1.0000 |
| single_token_cap_max_new1 | 4 | 50000 | 5.1988 | 2 | 0.0743 | 3474.9718 | nan |
| order2_history_g3 | 3 | 50000 | 20.9795 | 26 | 0.7430 | 145.3708 | 0.7828 |
| eos_variable_length_g2 | 2 | 50000 | 105.3459 | 110 | 0.6076 | 0.6688 | 0.6889 |
| eos_variable_length_g4 | 4 | 50000 | 103.5612 | 110 | 0.6546 | 0.6688 | 0.6883 |

Verdict: `{"alpha": 0.01, "primary_all_expected_counts_ge_10": true, "primary_correct_sampler_not_rejected": true, "negative_control_rejected": true, "extra_tests_not_rejected": {"target_only_reference": true, "one_token_rounds_g1": true, "gamma_gt_remaining_g4": true, "fully_accepted_draft_eq_target_g2": true, "single_token_cap_max_new1": true, "order2_history_g3": true, "eos_variable_length_g2": true, "eos_variable_length_g4": true}, "PASS": true}`

![toy](figures/toy_joint_distribution.png)

### Real-model sampler checks: **PASS**
- tokenizer/template mismatches: 0; vocab equal: True
- self-draft acceptance 1.0000 (35/35 fully accepted rounds)
- cap truncation exact: True; no token after EOS: True; padded batch == single decoding (first tokens): True
max TV split-prefill 3.30e-03; rollback consistency max TV target 3.85e-03, draft 7.63e-03.


## 2/3/4. Distillation
### Distillation runs
| method | seed | scored_math | scored_short | optimizer_updates | skipped_updates | presentations | truncated_at_quota | mean_resp_len_math | mean_resp_len_short | eos_terminated | length_terminated | KL_first5_updates | KL_last5_updates | peak_gpu_gb | adapter_params | frozen_backbone_params | teacher_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off | 6304 | 30000 | 10000 | 135 | 0 | 831 | 2 | 184.067 | 14.984 | 547 | 284 | 0.166 | 0.137 | 5.218 | 1081344 | 494032768 | 1543714304 |
| off | 6305 | 30000 | 10000 | 138 | 1 | 874 | 2 | 182.527 | 14.127 | 589 | 285 | 0.147 | 0.077 | 5.248 | 1081344 | 494032768 | 1543714304 |
| on | 6304 | 30000 | 10000 | 137 | 2 | 809 | 2 | 179.339 | 15.616 | 476 | 333 | 0.279 | 0.183 | 5.219 | 1081344 | 494032768 | 1543714304 |
| on | 6305 | 30000 | 10000 | 137 | 0 | 825 | 2 | 180.156 | 15.207 | 504 | 321 | 0.249 | 0.128 | 5.254 | 1081344 | 494032768 | 1543714304 |

### Cost breakdown (seconds)
| method | seed | teacher_response_generation_s | student_rollout_generation_s | teacher_scoring_s | student_fwd_bwd_s | optimizer_s | merge_s | total_incl_offline_s |
|---|---|---|---|---|---|---|---|---|
| off | 6304 | 109.027 | 0.000 | 36.712 | 123.265 | 1.150 | 10.746 | 281.770 |
| off | 6305 | 106.952 | 0.000 | 38.302 | 128.957 | 1.087 | 2.769 | 278.988 |
| on | 6304 | 0.000 | 1936.308 | 39.596 | 122.898 | 1.074 | 2.434 | 2103.342 |
| on | 6305 | 0.000 | 1905.885 | 39.605 | 122.171 | 1.104 | 2.887 | 2072.584 |

Training losses of the two methods are measured on *different* prefix distributions (teacher-sampled vs the student's own rollouts) and are therefore not directly comparable; compare methods on the common prefix banks below.

![curves](figures/distillation_curves.png)


## 5. Distribution alignment on common prefixes
### Mean next-token alignment to the teacher (token-weighted; identical prefix IDs per bank)
| bank | student | fkl | rkl | tv | acc | agree | n_tokens |
|---|---|---|---|---|---|---|---|
| exact_spec_original_gamma4 | off_6304 | 0.1500 | 0.1993 | 0.1094 | 0.8906 | 0.9016 | 3476 |
| exact_spec_original_gamma4 | off_6305 | 0.1504 | 0.2031 | 0.1095 | 0.8905 | 0.9013 | 3476 |
| exact_spec_original_gamma4 | on_6304 | 0.1546 | 0.2244 | 0.1156 | 0.8844 | 0.9002 | 3476 |
| exact_spec_original_gamma4 | on_6305 | 0.1511 | 0.2101 | 0.1114 | 0.8886 | 0.9019 | 3476 |
| exact_spec_original_gamma4 | original | 0.1833 | 0.2166 | 0.1169 | 0.8831 | 0.8869 | 3476 |
| original_draft | off_6304 | 0.2503 | 0.2734 | 0.1650 | 0.8350 | 0.8368 | 3921 |
| original_draft | off_6305 | 0.2454 | 0.2705 | 0.1641 | 0.8359 | 0.8381 | 3921 |
| original_draft | on_6304 | 0.2349 | 0.2809 | 0.1668 | 0.8332 | 0.8375 | 3921 |
| original_draft | on_6305 | 0.2366 | 0.2723 | 0.1644 | 0.8356 | 0.8340 | 3921 |
| original_draft | original | 0.2966 | 0.2864 | 0.1737 | 0.8263 | 0.8240 | 3921 |
| own_off_6304 | off_6304 | 0.1963 | 0.2288 | 0.1342 | 0.8658 | 0.8692 | 3508 |
| own_off_6304 | off_6305 | 0.1935 | 0.2287 | 0.1346 | 0.8654 | 0.8709 | 3508 |
| own_off_6304 | on_6304 | 0.1871 | 0.2451 | 0.1385 | 0.8615 | 0.8663 | 3508 |
| own_off_6304 | on_6305 | 0.1856 | 0.2298 | 0.1344 | 0.8656 | 0.8749 | 3508 |
| own_off_6304 | original | 0.2305 | 0.2407 | 0.1424 | 0.8576 | 0.8600 | 3508 |
| own_off_6305 | off_6304 | 0.1928 | 0.2214 | 0.1339 | 0.8661 | 0.8696 | 3352 |
| own_off_6305 | off_6305 | 0.1922 | 0.2180 | 0.1339 | 0.8661 | 0.8678 | 3352 |
| own_off_6305 | on_6304 | 0.1838 | 0.2348 | 0.1370 | 0.8630 | 0.8726 | 3352 |
| own_off_6305 | on_6305 | 0.1837 | 0.2215 | 0.1343 | 0.8657 | 0.8693 | 3352 |
| own_off_6305 | original | 0.2275 | 0.2287 | 0.1404 | 0.8596 | 0.8652 | 3352 |
| own_on_6304 | off_6304 | 0.2169 | 0.2496 | 0.1459 | 0.8541 | 0.8508 | 3546 |
| own_on_6304 | off_6305 | 0.2184 | 0.2538 | 0.1465 | 0.8535 | 0.8576 | 3546 |
| own_on_6304 | on_6304 | 0.2066 | 0.2667 | 0.1489 | 0.8511 | 0.8542 | 3546 |
| own_on_6304 | on_6305 | 0.2079 | 0.2557 | 0.1458 | 0.8542 | 0.8598 | 3546 |
| own_on_6304 | original | 0.2599 | 0.2721 | 0.1544 | 0.8456 | 0.8474 | 3546 |
| own_on_6305 | off_6304 | 0.1996 | 0.2261 | 0.1301 | 0.8699 | 0.8721 | 3479 |
| own_on_6305 | off_6305 | 0.1999 | 0.2289 | 0.1310 | 0.8690 | 0.8672 | 3479 |
| own_on_6305 | on_6304 | 0.1911 | 0.2486 | 0.1349 | 0.8651 | 0.8698 | 3479 |
| own_on_6305 | on_6305 | 0.1876 | 0.2315 | 0.1302 | 0.8698 | 0.8724 | 3479 |
| own_on_6305 | original | 0.2410 | 0.2442 | 0.1389 | 0.8611 | 0.8617 | 3479 |
| pure_original_draft | off_6304 | 0.1904 | 0.2111 | 0.1244 | 0.8756 | 0.8862 | 3665 |
| pure_original_draft | off_6305 | 0.1887 | 0.2110 | 0.1246 | 0.8754 | 0.8810 | 3665 |
| pure_original_draft | on_6304 | 0.1815 | 0.2261 | 0.1276 | 0.8724 | 0.8829 | 3665 |
| pure_original_draft | on_6305 | 0.1825 | 0.2171 | 0.1255 | 0.8745 | 0.8851 | 3665 |
| pure_original_draft | original | 0.2251 | 0.2199 | 0.1298 | 0.8702 | 0.8748 | 3665 |
| pure_teacher | off_6304 | 0.1498 | 0.2056 | 0.1120 | 0.8880 | 0.8951 | 3478 |
| pure_teacher | off_6305 | 0.1478 | 0.2014 | 0.1117 | 0.8883 | 0.8976 | 3478 |
| pure_teacher | on_6304 | 0.1525 | 0.2287 | 0.1173 | 0.8827 | 0.8962 | 3478 |
| pure_teacher | on_6305 | 0.1478 | 0.2115 | 0.1136 | 0.8864 | 0.8962 | 3478 |
| pure_teacher | original | 0.1761 | 0.2070 | 0.1165 | 0.8835 | 0.8879 | 3478 |
| teacher | off_6304 | 0.1784 | 0.2303 | 0.1325 | 0.8675 | 0.8790 | 3728 |
| teacher | off_6305 | 0.1786 | 0.2311 | 0.1328 | 0.8672 | 0.8774 | 3728 |
| teacher | on_6304 | 0.1782 | 0.2529 | 0.1381 | 0.8619 | 0.8729 | 3728 |
| teacher | on_6305 | 0.1779 | 0.2444 | 0.1354 | 0.8646 | 0.8788 | 3728 |
| teacher | original | 0.2157 | 0.2399 | 0.1377 | 0.8623 | 0.8678 | 3728 |

### By workload (domain)
| bank | student | domain | fkl | rkl | tv | acc | agree |
|---|---|---|---|---|---|---|---|
| exact_spec_original_gamma4 | off_6304 | math | 0.1265 | 0.1769 | 0.1000 | 0.9000 | 0.9102 |
| exact_spec_original_gamma4 | off_6304 | short_familiar | 0.1783 | 0.2115 | 0.1427 | 0.8573 | 0.8621 |
| exact_spec_original_gamma4 | off_6304 | short_shifted | 0.4503 | 0.5236 | 0.1731 | 0.8269 | 0.8659 |
| exact_spec_original_gamma4 | off_6305 | math | 0.1264 | 0.1791 | 0.1002 | 0.8998 | 0.9088 |
| exact_spec_original_gamma4 | off_6305 | short_familiar | 0.1764 | 0.2236 | 0.1417 | 0.8583 | 0.8775 |
| exact_spec_original_gamma4 | off_6305 | short_shifted | 0.4650 | 0.5311 | 0.1760 | 0.8240 | 0.8436 |
| exact_spec_original_gamma4 | on_6304 | math | 0.1314 | 0.2029 | 0.1063 | 0.8937 | 0.9081 |
| exact_spec_original_gamma4 | on_6304 | short_familiar | 0.1907 | 0.2316 | 0.1497 | 0.8503 | 0.8731 |
| exact_spec_original_gamma4 | on_6304 | short_shifted | 0.4299 | 0.5465 | 0.1763 | 0.8237 | 0.8436 |
| exact_spec_original_gamma4 | on_6305 | math | 0.1289 | 0.1872 | 0.1016 | 0.8984 | 0.9102 |
| exact_spec_original_gamma4 | on_6305 | short_familiar | 0.1868 | 0.2317 | 0.1473 | 0.8527 | 0.8643 |
| exact_spec_original_gamma4 | on_6305 | short_shifted | 0.4125 | 0.5175 | 0.1754 | 0.8246 | 0.8659 |
| exact_spec_original_gamma4 | original | math | 0.1394 | 0.1619 | 0.0985 | 0.9015 | 0.9063 |
| exact_spec_original_gamma4 | original | short_familiar | 0.3538 | 0.4545 | 0.2130 | 0.7870 | 0.7746 |
| exact_spec_original_gamma4 | original | short_shifted | 0.4446 | 0.4770 | 0.1640 | 0.8360 | 0.8659 |
| teacher | off_6304 | math | 0.1530 | 0.2005 | 0.1197 | 0.8803 | 0.8870 |
| teacher | off_6304 | short_familiar | 0.2206 | 0.2808 | 0.1695 | 0.8305 | 0.8522 |
| teacher | off_6304 | short_shifted | 0.3273 | 0.4024 | 0.1817 | 0.8183 | 0.8550 |
| teacher | off_6305 | math | 0.1533 | 0.1979 | 0.1197 | 0.8803 | 0.8849 |
| teacher | off_6305 | short_familiar | 0.2246 | 0.2990 | 0.1706 | 0.8294 | 0.8504 |
| teacher | off_6305 | short_shifted | 0.3201 | 0.4045 | 0.1836 | 0.8164 | 0.8580 |
| teacher | on_6304 | math | 0.1542 | 0.2242 | 0.1257 | 0.8743 | 0.8803 |
| teacher | on_6304 | short_familiar | 0.2275 | 0.3028 | 0.1753 | 0.8247 | 0.8467 |
| teacher | on_6304 | short_shifted | 0.3036 | 0.4168 | 0.1834 | 0.8166 | 0.8520 |
| teacher | on_6305 | math | 0.1542 | 0.2136 | 0.1223 | 0.8777 | 0.8863 |
| teacher | on_6305 | short_familiar | 0.2270 | 0.3040 | 0.1744 | 0.8256 | 0.8467 |
| teacher | on_6305 | short_shifted | 0.3006 | 0.4104 | 0.1840 | 0.8160 | 0.8671 |
| teacher | original | math | 0.1733 | 0.1876 | 0.1190 | 0.8810 | 0.8852 |
| teacher | original | short_familiar | 0.3708 | 0.4291 | 0.2109 | 0.7891 | 0.7774 |
| teacher | original | short_shifted | 0.3238 | 0.3767 | 0.1771 | 0.8229 | 0.8671 |

### By response position bin
| bank | student | bin | fkl | rkl | tv | acc | agree |
|---|---|---|---|---|---|---|---|
| exact_spec_original_gamma4 | off_6304 | 1-16 | 0.1689 | 0.2171 | 0.1147 | 0.8853 | 0.9066 |
| exact_spec_original_gamma4 | off_6304 | 17-32 | 0.1779 | 0.2236 | 0.1342 | 0.8658 | 0.8799 |
| exact_spec_original_gamma4 | off_6304 | 33-64 | 0.1704 | 0.2347 | 0.1248 | 0.8752 | 0.8760 |
| exact_spec_original_gamma4 | off_6304 | 65-192 | 0.0936 | 0.1292 | 0.0718 | 0.9282 | 0.9401 |
| exact_spec_original_gamma4 | off_6305 | 1-16 | 0.1648 | 0.2138 | 0.1110 | 0.8890 | 0.9141 |
| exact_spec_original_gamma4 | off_6305 | 17-32 | 0.1798 | 0.2342 | 0.1362 | 0.8638 | 0.8815 |
| exact_spec_original_gamma4 | off_6305 | 33-64 | 0.1715 | 0.2349 | 0.1251 | 0.8749 | 0.8714 |
| exact_spec_original_gamma4 | off_6305 | 65-192 | 0.0960 | 0.1386 | 0.0739 | 0.9261 | 0.9370 |
| exact_spec_original_gamma4 | on_6304 | 1-16 | 0.1622 | 0.2171 | 0.1118 | 0.8882 | 0.9103 |
| exact_spec_original_gamma4 | on_6304 | 17-32 | 0.1844 | 0.2516 | 0.1421 | 0.8579 | 0.8799 |
| exact_spec_original_gamma4 | on_6304 | 33-64 | 0.1758 | 0.2598 | 0.1321 | 0.8679 | 0.8733 |
| exact_spec_original_gamma4 | on_6304 | 65-192 | 0.1055 | 0.1734 | 0.0834 | 0.9166 | 0.9349 |
| exact_spec_original_gamma4 | on_6305 | 1-16 | 0.1602 | 0.2085 | 0.1105 | 0.8895 | 0.9116 |
| exact_spec_original_gamma4 | on_6305 | 17-32 | 0.1843 | 0.2353 | 0.1366 | 0.8634 | 0.8864 |
| exact_spec_original_gamma4 | on_6305 | 33-64 | 0.1702 | 0.2437 | 0.1271 | 0.8729 | 0.8724 |
| exact_spec_original_gamma4 | on_6305 | 65-192 | 0.1009 | 0.1575 | 0.0785 | 0.9215 | 0.9370 |
| exact_spec_original_gamma4 | original | 1-16 | 0.2377 | 0.2825 | 0.1390 | 0.8610 | 0.8780 |
| exact_spec_original_gamma4 | original | 17-32 | 0.2274 | 0.2633 | 0.1459 | 0.8541 | 0.8653 |
| exact_spec_original_gamma4 | original | 33-64 | 0.1925 | 0.2278 | 0.1253 | 0.8747 | 0.8623 |
| exact_spec_original_gamma4 | original | 65-192 | 0.0998 | 0.1197 | 0.0706 | 0.9294 | 0.9360 |
| teacher | off_6304 | 1-16 | 0.1630 | 0.2100 | 0.1161 | 0.8839 | 0.9098 |
| teacher | off_6304 | 17-32 | 0.2061 | 0.2807 | 0.1613 | 0.8387 | 0.8403 |
| teacher | off_6304 | 33-64 | 0.1797 | 0.2366 | 0.1362 | 0.8638 | 0.8738 |
| teacher | off_6304 | 65-192 | 0.1719 | 0.2075 | 0.1230 | 0.8770 | 0.8853 |
| teacher | off_6305 | 1-16 | 0.1575 | 0.2036 | 0.1142 | 0.8858 | 0.9122 |
| teacher | off_6305 | 17-32 | 0.2060 | 0.2800 | 0.1609 | 0.8391 | 0.8372 |
| teacher | off_6305 | 33-64 | 0.1809 | 0.2390 | 0.1377 | 0.8623 | 0.8713 |
| teacher | off_6305 | 65-192 | 0.1755 | 0.2129 | 0.1243 | 0.8757 | 0.8824 |
| teacher | on_6304 | 1-16 | 0.1544 | 0.2135 | 0.1160 | 0.8840 | 0.9023 |
| teacher | on_6304 | 17-32 | 0.2092 | 0.3030 | 0.1662 | 0.8338 | 0.8310 |
| teacher | on_6304 | 33-64 | 0.1842 | 0.2656 | 0.1436 | 0.8564 | 0.8787 |
| teacher | on_6304 | 65-192 | 0.1706 | 0.2375 | 0.1314 | 0.8686 | 0.8690 |
| teacher | on_6305 | 1-16 | 0.1531 | 0.2078 | 0.1144 | 0.8856 | 0.9085 |
| teacher | on_6305 | 17-32 | 0.2135 | 0.2965 | 0.1641 | 0.8359 | 0.8434 |
| teacher | on_6305 | 33-64 | 0.1834 | 0.2596 | 0.1414 | 0.8586 | 0.8770 |
| teacher | on_6305 | 65-192 | 0.1687 | 0.2226 | 0.1269 | 0.8731 | 0.8795 |
| teacher | original | 1-16 | 0.2198 | 0.2523 | 0.1344 | 0.8656 | 0.8900 |
| teacher | original | 17-32 | 0.2681 | 0.3037 | 0.1705 | 0.8295 | 0.8217 |
| teacher | original | 33-64 | 0.2042 | 0.2281 | 0.1352 | 0.8648 | 0.8705 |
| teacher | original | 65-192 | 0.1937 | 0.2049 | 0.1229 | 0.8771 | 0.8757 |

### Method level with training-seed dispersion (mean and std over the 2 training seeds; min/max in tables/alignment CSV)
| bank | method | fkl_mean | fkl_std | rkl_mean | rkl_std | tv_mean | tv_std | acc_mean | acc_std | agree_mean | agree_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact_spec_original_gamma4 | off | 0.1502 | 0.0003 | 0.2012 | 0.0027 | 0.1094 | 0.0001 | 0.8906 | 0.0001 | 0.9015 | 0.0002 |
| exact_spec_original_gamma4 | on | 0.1528 | 0.0025 | 0.2172 | 0.0101 | 0.1135 | 0.0030 | 0.8865 | 0.0030 | 0.9010 | 0.0012 |
| original_draft | off | 0.2479 | 0.0035 | 0.2720 | 0.0021 | 0.1646 | 0.0007 | 0.8354 | 0.0007 | 0.8374 | 0.0009 |
| original_draft | on | 0.2358 | 0.0012 | 0.2766 | 0.0061 | 0.1656 | 0.0017 | 0.8344 | 0.0017 | 0.8358 | 0.0025 |
| teacher | off | 0.1785 | 0.0001 | 0.2307 | 0.0006 | 0.1327 | 0.0002 | 0.8673 | 0.0002 | 0.8782 | 0.0011 |
| teacher | on | 0.1781 | 0.0002 | 0.2486 | 0.0060 | 0.1368 | 0.0019 | 0.8632 | 0.0019 | 0.8758 | 0.0042 |

### Paired bootstrap (over prompts) of expected one-token acceptance differences
| bank | seed | contrast | d_expected_acceptance |
|---|---|---|---|
| teacher | 6304 | on - off | -0.0056 [-0.0072, -0.0041] |
| teacher | 6304 | on - original | -0.0004 [-0.0042, 0.0035] |
| teacher | 6304 | off - original | 0.0052 [0.0016, 0.0091] |
| teacher | 6305 | on - off | -0.0026 [-0.0043, -0.0010] |
| teacher | 6305 | on - original | 0.0023 [-0.0014, 0.0064] |
| teacher | 6305 | off - original | 0.0049 [0.0012, 0.0088] |
| exact_spec_original_gamma4 | 6304 | on - off | -0.0063 [-0.0079, -0.0045] |
| exact_spec_original_gamma4 | 6304 | on - original | 0.0013 [-0.0033, 0.0068] |
| exact_spec_original_gamma4 | 6304 | off - original | 0.0075 [0.0030, 0.0128] |
| exact_spec_original_gamma4 | 6305 | on - off | -0.0019 [-0.0035, -0.0003] |
| exact_spec_original_gamma4 | 6305 | on - original | 0.0055 [0.0008, 0.0107] |
| exact_spec_original_gamma4 | 6305 | off - original | 0.0074 [0.0026, 0.0129] |
| original_draft | 6304 | on - off | -0.0018 [-0.0036, -0.0001] |
| original_draft | 6304 | on - original | 0.0069 [0.0029, 0.0109] |
| original_draft | 6304 | off - original | 0.0087 [0.0053, 0.0125] |
| original_draft | 6305 | on - off | -0.0003 [-0.0018, 0.0011] |
| original_draft | 6305 | on - original | 0.0093 [0.0058, 0.0132] |
| original_draft | 6305 | off - original | 0.0096 [0.0065, 0.0132] |

### Students evaluated on every student's own frozen rollouts (exposure test)
| bank | student | acc | fkl | tv |
|---|---|---|---|---|
| own_off_6304 | off_6304 | 0.8658 | 0.1963 | 0.1342 |
| own_off_6304 | off_6305 | 0.8654 | 0.1935 | 0.1346 |
| own_off_6304 | on_6304 | 0.8615 | 0.1871 | 0.1385 |
| own_off_6304 | on_6305 | 0.8656 | 0.1856 | 0.1344 |
| own_off_6304 | original | 0.8576 | 0.2305 | 0.1424 |
| own_off_6305 | off_6304 | 0.8661 | 0.1928 | 0.1339 |
| own_off_6305 | off_6305 | 0.8661 | 0.1922 | 0.1339 |
| own_off_6305 | on_6304 | 0.8630 | 0.1838 | 0.1370 |
| own_off_6305 | on_6305 | 0.8657 | 0.1837 | 0.1343 |
| own_off_6305 | original | 0.8596 | 0.2275 | 0.1404 |
| own_on_6304 | off_6304 | 0.8541 | 0.2169 | 0.1459 |
| own_on_6304 | off_6305 | 0.8535 | 0.2184 | 0.1465 |
| own_on_6304 | on_6304 | 0.8511 | 0.2066 | 0.1489 |
| own_on_6304 | on_6305 | 0.8542 | 0.2079 | 0.1458 |
| own_on_6304 | original | 0.8456 | 0.2599 | 0.1544 |
| own_on_6305 | off_6304 | 0.8699 | 0.1996 | 0.1301 |
| own_on_6305 | off_6305 | 0.8690 | 0.1999 | 0.1310 |
| own_on_6305 | on_6304 | 0.8651 | 0.1911 | 0.1349 |
| own_on_6305 | on_6305 | 0.8698 | 0.1876 | 0.1302 |
| own_on_6305 | original | 0.8611 | 0.2410 | 0.1389 |

![alignment](figures/alignment_acc_by_bin.png)

### Distributional consistency: randomized-PIT KS test of saved prefixes against the exact target law
Tokens drawn from the target conditional have i.i.d. U(0,1) PIT values; `uniform_not_rejected_at_0.01` should be True for banks that sample the target law.
| bank | n_tokens | ks_stat | p_value | mean_pit | mean_target_nll | uniform_not_rejected_at_0.01 |
|---|---|---|---|---|---|---|
| exact_spec_original_gamma4 | 11461 | 0.0078 | 0.4785 | 0.5002 | 0.3674 | True |
| original_draft | 13633 | 0.0483 | 0.0000 | 0.5262 | 1.7607 | False |
| own_off_6304 | 11385 | 0.0196 | 0.0003 | 0.4964 | 0.9355 | False |
| own_off_6305 | 11241 | 0.0198 | 0.0003 | 0.5037 | 0.9107 | False |
| own_on_6304 | 11716 | 0.0283 | 0.0000 | 0.5013 | 1.3180 | False |
| own_on_6305 | 11668 | 0.0244 | 0.0000 | 0.4941 | 0.9867 | False |
| pure_original_draft | 12547 | 0.0119 | 0.0563 | 0.4999 | 0.7298 | True |
| pure_teacher | 11142 | 0.0042 | 0.9879 | 0.4997 | 0.3853 | True |
| teacher | 12074 | 0.0456 | 0.0000 | 0.5262 | 1.0165 | False |

Original-draft alignment, exact-speculative bank minus teacher bank (bootstrap over prompts):
| metric | spec_minus_teacher | lo | hi | zero_in_ci |
|---|---|---|---|---|
| fkl | -0.0324 | -0.0710 | 0.0056 | True |
| rkl | -0.0233 | -0.0657 | 0.0212 | True |
| tv | -0.0208 | -0.0395 | -0.0021 | False |
| acc | 0.0208 | 0.0016 | 0.0396 | False |
| agree | 0.0192 | -0.0050 | 0.0435 | True |


## 6/7. Speculative execution and cost

### Speculative decoding vs adjacent target-only (final stage; 95% paired bootstrap over prompts)
| draft | gamma | accepted/examined | accepted/proposed | mean_accepted_prefix/verif | target_passes/out_tok | draft_passes/out_tok | tok/s target-only | tok/s speculative | speedup S (agg, incl. prefill) | speedup S (decode only) | mean per-prompt ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 0.866 [0.847, 0.884] | 0.800 [0.773, 0.826] | 1.572 | 0.392 | 0.771 | 28.511 | 27.645 | 0.970 [0.948, 0.991] | 0.991 [0.969, 1.013] | 0.906 [0.878, 0.934] |
| original | 4 | 0.858 [0.843, 0.874] | 0.673 [0.645, 0.703] | 2.606 | 0.279 | 1.081 | 28.519 | 24.339 | 0.853 [0.827, 0.881] | 0.868 [0.841, 0.897] | 0.790 [0.755, 0.825] |
| off_6304 | 2 | 0.880 [0.866, 0.894] | 0.819 [0.800, 0.839] | 1.607 | 0.387 | 0.760 | 28.397 | 27.895 | 0.982 [0.966, 0.999] | 1.007 [0.990, 1.023] | 0.904 [0.876, 0.932] |
| off_6304 | 4 | 0.869 [0.854, 0.884] | 0.698 [0.669, 0.728] | 2.693 | 0.273 | 1.054 | 28.283 | 24.823 | 0.878 [0.851, 0.905] | 0.892 [0.865, 0.921] | 0.813 [0.777, 0.851] |
| off_6305 | 2 | 0.859 [0.843, 0.876] | 0.790 [0.768, 0.815] | 1.548 | 0.396 | 0.776 | 28.161 | 27.127 | 0.963 [0.947, 0.981] | 0.985 [0.967, 1.004] | 0.898 [0.873, 0.925] |
| off_6305 | 4 | 0.870 [0.856, 0.886] | 0.697 [0.668, 0.727] | 2.684 | 0.274 | 1.054 | 28.255 | 24.690 | 0.874 [0.847, 0.900] | 0.889 [0.861, 0.918] | 0.813 [0.778, 0.847] |
| on_6304 | 2 | 0.864 [0.850, 0.879] | 0.801 [0.780, 0.824] | 1.570 | 0.392 | 0.769 | 28.272 | 27.552 | 0.975 [0.957, 0.991] | 0.995 [0.978, 1.012] | 0.905 [0.876, 0.934] |
| on_6304 | 4 | 0.855 [0.840, 0.870] | 0.672 [0.643, 0.702] | 2.600 | 0.280 | 1.084 | 28.193 | 24.071 | 0.854 [0.827, 0.880] | 0.867 [0.839, 0.895] | 0.803 [0.770, 0.837] |
| on_6305 | 2 | 0.876 [0.861, 0.891] | 0.817 [0.796, 0.837] | 1.602 | 0.388 | 0.761 | 28.184 | 27.693 | 0.983 [0.965, 1.000] | 1.005 [0.987, 1.023] | 0.906 [0.875, 0.934] |

### Paired contrasts (same prompts; difference of speedups / acceptance)
| gamma | contrast | dSpeedup | dAcceptance |
|---|---|---|---|
| 2 | on_6304 - off_6304 | -0.008 [-0.023, 0.007] | -0.016 [-0.030, -0.004] |
| 2 | on_6304 - original | 0.005 [-0.016, 0.026] | -0.002 [-0.022, 0.018] |
| 2 | off_6304 - original | 0.013 [-0.009, 0.034] | 0.015 [-0.005, 0.036] |
| 2 | on_6305 - off_6305 | 0.019 [0.002, 0.036] | 0.017 [0.003, 0.033] |
| 2 | on_6305 - original | 0.013 [-0.007, 0.033] | 0.010 [-0.009, 0.030] |
| 2 | off_6305 - original | -0.006 [-0.028, 0.017] | -0.007 [-0.028, 0.016] |
| 2 | on (seed-mean) - off (seed-mean) | 0.006 [-0.006, 0.017] |  |
| 2 | on (seed-mean) - original (seed-mean) | 0.009 [-0.010, 0.028] |  |
| 2 | off (seed-mean) - original (seed-mean) | 0.003 [-0.017, 0.024] |  |
| 4 | on_6304 - off_6304 | -0.024 [-0.049, -0.001] | -0.014 [-0.029, 0.001] |
| 4 | on_6304 - original | 0.000 [-0.030, 0.031] | -0.003 [-0.021, 0.016] |
| 4 | off_6304 - original | 0.024 [0.001, 0.051] | 0.010 [-0.005, 0.027] |
| 4 | off_6305 - original | 0.020 [-0.008, 0.051] | 0.012 [-0.005, 0.030] |
| 4 | off (seed-mean) - original (seed-mean) | 0.022 [-0.002, 0.049] |  |

### By workload
| domain | draft | gamma | n_prompts | accepted/examined | speedup S | mean_out_tokens |
|---|---|---|---|---|---|---|
| math | original | 2 | 60 | 0.895 | 1.019 | 64.000 |
| math | original | 4 | 60 | 0.872 | 0.898 | 64.000 |
| math | off_6304 | 2 | 60 | 0.888 | 1.011 | 63.550 |
| math | off_6304 | 4 | 60 | 0.883 | 0.927 | 64.000 |
| math | off_6305 | 2 | 60 | 0.868 | 0.992 | 64.000 |
| math | off_6305 | 4 | 60 | 0.880 | 0.914 | 64.000 |
| math | on_6304 | 2 | 60 | 0.875 | 1.004 | 64.000 |
| math | on_6304 | 4 | 60 | 0.864 | 0.890 | 64.000 |
| math | on_6305 | 2 | 60 | 0.885 | 1.011 | 64.000 |
| short_familiar | original | 2 | 30 | 0.736 | 0.810 | 22.667 |
| short_familiar | original | 4 | 30 | 0.795 | 0.711 | 21.000 |
| short_familiar | off_6304 | 2 | 30 | 0.893 | 0.934 | 19.767 |
| short_familiar | off_6304 | 4 | 30 | 0.847 | 0.788 | 24.100 |
| short_familiar | off_6305 | 2 | 30 | 0.872 | 0.926 | 21.833 |
| short_familiar | off_6305 | 4 | 30 | 0.862 | 0.783 | 19.767 |
| short_familiar | on_6304 | 2 | 30 | 0.854 | 0.921 | 24.333 |
| short_familiar | on_6304 | 4 | 30 | 0.850 | 0.783 | 22.000 |
| short_familiar | on_6305 | 2 | 30 | 0.872 | 0.906 | 19.233 |
| short_shifted | original | 2 | 30 | 0.836 | 0.888 | 13.933 |
| short_shifted | original | 4 | 30 | 0.829 | 0.730 | 11.067 |
| short_shifted | off_6304 | 2 | 30 | 0.790 | 0.819 | 12.133 |
| short_shifted | off_6304 | 4 | 30 | 0.787 | 0.709 | 14.800 |
| short_shifted | off_6305 | 2 | 30 | 0.759 | 0.816 | 13.500 |
| short_shifted | off_6305 | 4 | 30 | 0.803 | 0.735 | 14.967 |
| short_shifted | on_6304 | 2 | 30 | 0.796 | 0.868 | 15.333 |
| short_shifted | on_6304 | 4 | 30 | 0.791 | 0.716 | 14.400 |
| short_shifted | on_6305 | 2 | 30 | 0.813 | 0.893 | 16.033 |

### By output-length bin (prompt binned by its target-only mean length)
| output_len_bin | n_prompts | draft | gamma | accepted/examined | speedup S |
|---|---|---|---|---|---|
| 1-4 | 21 | original | 2 | 0.948 | 0.781 |
| 1-4 | 21 | original | 4 | 0.978 | 0.517 |
| 1-4 | 21 | off_6304 | 2 | 1.000 | 0.678 |
| 1-4 | 21 | off_6304 | 4 | 0.978 | 0.526 |
| 1-4 | 21 | off_6305 | 2 | 1.000 | 0.679 |
| 1-4 | 21 | off_6305 | 4 | 0.978 | 0.525 |
| 1-4 | 21 | on_6304 | 2 | 0.977 | 0.655 |
| 1-4 | 21 | on_6304 | 4 | 0.979 | 0.530 |
| 1-4 | 21 | on_6305 | 2 | 0.977 | 0.660 |
| 5-16 | 19 | original | 2 | 0.808 | 0.952 |
| 5-16 | 19 | original | 4 | 0.821 | 0.808 |
| 5-16 | 19 | off_6304 | 2 | 0.834 | 0.943 |
| 5-16 | 19 | off_6304 | 4 | 0.836 | 0.817 |
| 5-16 | 19 | off_6305 | 2 | 0.812 | 0.924 |
| 5-16 | 19 | off_6305 | 4 | 0.833 | 0.788 |
| 5-16 | 19 | on_6304 | 2 | 0.831 | 0.977 |
| 5-16 | 19 | on_6304 | 4 | 0.847 | 0.802 |
| 5-16 | 19 | on_6305 | 2 | 0.841 | 0.961 |
| 17-63 | 15 | original | 2 | 0.745 | 0.848 |
| 17-63 | 15 | original | 4 | 0.792 | 0.738 |
| 17-63 | 15 | off_6304 | 2 | 0.860 | 0.928 |
| 17-63 | 15 | off_6304 | 4 | 0.808 | 0.756 |
| 17-63 | 15 | off_6305 | 2 | 0.808 | 0.897 |
| 17-63 | 15 | off_6305 | 4 | 0.838 | 0.811 |
| 17-63 | 15 | on_6304 | 2 | 0.844 | 0.936 |
| 17-63 | 15 | on_6304 | 4 | 0.798 | 0.763 |
| 17-63 | 15 | on_6305 | 2 | 0.846 | 0.928 |
| 64 (cap) | 65 | original | 2 | 0.887 | 1.006 |
| 64 (cap) | 65 | original | 4 | 0.869 | 0.889 |
| 64 (cap) | 65 | off_6304 | 2 | 0.885 | 1.005 |
| 64 (cap) | 65 | off_6304 | 4 | 0.878 | 0.918 |
| 64 (cap) | 65 | off_6305 | 2 | 0.867 | 0.988 |
| 64 (cap) | 65 | off_6305 | 4 | 0.876 | 0.903 |
| 64 (cap) | 65 | on_6304 | 2 | 0.869 | 0.995 |
| 64 (cap) | 65 | on_6304 | 4 | 0.863 | 0.885 |
| 64 (cap) | 65 | on_6305 | 2 | 0.881 | 1.004 |

### Cost model: projected vs measured speedup, break-even acceptance
S_hat = (1 + sum_j alpha^j) / (gamma*c + v_gamma) with alpha_hat = accepted/examined. v_gamma = cost of the (gamma+1)-token target verification pass / one target decode step. The projection excludes EOS, variable-prefix acceptance, prefill, sampling and host overhead.
| draft | gamma | c (draft/target step) | v_gamma (verify/step) | alpha_hat | projected S_hat | measured S (decode-only) | measured S (incl prefill) | break-even alpha | alpha_hat > break-even |
|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 0.825 | 0.981 | 0.866 | 0.994 | 0.991 | 0.970 | 0.872 | False |
| original | 4 | 0.825 | 0.958 | 0.858 | 0.885 | 0.868 | 0.853 | 0.920 | False |
| off_6304 | 2 | 0.853 | 0.981 | 0.880 | 0.988 | 1.007 | 0.982 | 0.891 | False |
| off_6304 | 4 | 0.853 | 0.958 | 0.869 | 0.881 | 0.892 | 0.878 | 0.932 | False |
| off_6305 | 2 | 0.825 | 0.981 | 0.859 | 0.987 | 0.985 | 0.963 | 0.871 | False |
| off_6305 | 4 | 0.825 | 0.958 | 0.870 | 0.907 | 0.889 | 0.874 | 0.920 | False |
| on_6304 | 2 | 0.826 | 0.981 | 0.864 | 0.991 | 0.995 | 0.975 | 0.872 | False |
| on_6304 | 4 | 0.826 | 0.958 | 0.855 | 0.879 | 0.867 | 0.854 | 0.920 | False |
| on_6305 | 2 | 0.828 | 0.981 | 0.876 | 1.002 | 1.005 | 0.983 | 0.874 | True |

### Fixed-64-token math diagnostic (EOS ignored for timing only)
| draft | gamma | n_prompts | accepted/examined | speedup S (EOS ignored, exactly 64 tok) |
|---|---|---|---|---|
| original | 2 | 24 | 0.864 | 0.992 [0.962, 1.023] |
| original | 4 | 24 | 0.888 | 0.933 [0.886, 0.978] |
| off_6304 | 2 | 24 | 0.866 | 0.995 [0.958, 1.027] |
| off_6304 | 4 | 24 | 0.878 | 0.909 [0.874, 0.944] |
| off_6305 | 2 | 24 | 0.866 | 0.988 [0.958, 1.017] |
| off_6305 | 4 | 24 | 0.890 | 0.934 [0.891, 0.982] |
| on_6304 | 2 | 24 | 0.872 | 0.994 [0.967, 1.021] |
| on_6304 | 4 | 24 | 0.881 | 0.914 [0.883, 0.951] |
| on_6305 | 2 | 24 | 0.878 | 1.006 [0.975, 1.036] |
| on_6305 | 4 | 24 | 0.871 | 0.888 [0.849, 0.928] |

### Peak allocated GPU memory (GB)
Target only (no draft resident): peak 2.90 GB (weights 2.88 GB).

| draft | gamma | peak_allocated_gb |
|---|---|---|
| off_6304 | 2 | 3.837 |
| off_6304 | 4 | 3.847 |
| off_6305 | 2 | 3.837 |
| off_6305 | 4 | 3.847 |
| on_6304 | 2 | 3.838 |
| on_6304 | 4 | 3.847 |
| on_6305 | 2 | 3.837 |
| on_6305 | 4 | 3.846 |
| original | 2 | 3.838 |
| original | 4 | 3.847 |

### EOS / truncation frequency (speculative runs, 64-token cap)
| domain | runs | eos_frac | truncated_at_cap | mean_new_tokens |
|---|---|---|---|---|
| math | 540 | 0.002 | 0.998 | 63.950 |
| short_familiar | 270 | 0.904 | 0.096 | 21.633 |
| short_shifted | 270 | 0.867 | 0.133 | 14.019 |

### Isolated decode-step costs (median, cached context of the given length)
| context_len | target_step_ms | target_verify_3tok_ms | target_verify_5tok_ms | draft_step_ms[original] | draft_step_ms[off_6304] | draft_step_ms[off_6305] | draft_step_ms[on_6304] | draft_step_ms[on_6305] | UNMERGED_adapter_step_ms[off_6304] |
|---|---|---|---|---|---|---|---|---|---|
| 32.000 | 33.887 | 32.943 | 32.599 | 27.932 | 28.360 | 27.971 | 27.963 | 28.042 | 43.782 |
| 128.000 | 34.009 | 32.544 | 32.509 | 28.056 | 29.014 | 28.006 | 28.013 | 28.090 | 43.710 |
| 512.000 | 34.025 | 34.484 | 32.572 | 28.117 | 29.518 | 28.090 | 28.253 | 28.300 | 43.278 |

### Deployment break-even (upfront distillation + merging cost / measured per-request saving)
Per-request time is the mean over the 120 evaluation prompts at the 64-token cap; real deployments with other prompt mixes will differ. 'never' means the measured saving is not positive.
| student | gamma | upfront_cost_s | mean_request_s_target_only | mean_request_s_original_draft_spec | mean_request_s_this_student_spec | saving_vs_original_draft_s/request | break_even_requests_vs_original | saving_vs_target_only_s/request | break_even_requests_vs_target_only |
|---|---|---|---|---|---|---|---|---|---|
| off_6304 | 2 | 281.8 | 1.4 | 1.5 | 1.4 | 0.1 | 4435.4 | 0.0 | 229815.6 |
| off_6304 | 4 | 281.8 | 1.4 | 1.6 | 1.7 | -0.0 | never (no saving) | -0.2 | never (slower than target-only) |
| off_6305 | 2 | 279.0 | 1.4 | 1.5 | 1.5 | -0.0 | never (no saving) | -0.1 | never (slower than target-only) |
| off_6305 | 4 | 279.0 | 1.4 | 1.6 | 1.6 | -0.0 | never (no saving) | -0.2 | never (slower than target-only) |
| on_6304 | 2 | 2103.3 | 1.4 | 1.5 | 1.5 | -0.0 | never (no saving) | -0.1 | never (slower than target-only) |
| on_6304 | 4 | 2103.3 | 1.4 | 1.6 | 1.7 | -0.1 | never (no saving) | -0.3 | never (slower than target-only) |
| on_6305 | 2 | 2072.6 | 1.4 | 1.5 | 1.5 | 0.0 | 141995.9 | -0.0 | never (slower than target-only) |


## 7. Standalone answer quality
Standalone model quality (NOT speculative output). Math = final-answer accuracy at the 512-token cap; short = exact match at the 32-token cap.
| model | mode | domain | n_prompts | accuracy | contains_answer | truncated_frac | unextractable_frac | mean_tokens |
|---|---|---|---|---|---|---|---|---|
| off_6304 | greedy | math | 60 | 0.433 [0.317, 0.550] | 0.433 | 0.100 | 0.000 | 298.050 |
| off_6304 | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 1.000 | 0.000 | 0.000 | 7.700 |
| off_6304 | greedy | short_shifted | 30 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 0.000 | 2.933 |
| off_6304 | temp1 | math | 60 | 0.275 [0.183, 0.383] | 0.275 | 0.117 | 0.000 | 293.225 |
| off_6304 | temp1 | short_familiar | 30 | 0.350 [0.183, 0.517] | 0.933 | 0.250 | 0.000 | 14.517 |
| off_6304 | temp1 | short_shifted | 30 | 0.917 [0.850, 0.983] | 0.983 | 0.017 | 0.000 | 4.000 |
| off_6305 | greedy | math | 60 | 0.533 [0.417, 0.650] | 0.533 | 0.017 | 0.000 | 279.683 |
| off_6305 | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 1.000 | 0.000 | 0.000 | 7.933 |
| off_6305 | greedy | short_shifted | 30 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 0.000 | 2.933 |
| off_6305 | temp1 | math | 60 | 0.242 [0.158, 0.333] | 0.242 | 0.125 | 0.000 | 294.742 |
| off_6305 | temp1 | short_familiar | 30 | 0.350 [0.183, 0.517] | 0.967 | 0.250 | 0.000 | 14.750 |
| off_6305 | temp1 | short_shifted | 30 | 0.917 [0.850, 0.983] | 0.950 | 0.017 | 0.000 | 4.167 |
| on_6304 | greedy | math | 60 | 0.517 [0.383, 0.633] | 0.517 | 0.017 | 0.000 | 283.767 |
| on_6304 | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 1.000 | 0.133 | 0.000 | 10.167 |
| on_6304 | greedy | short_shifted | 30 | 1.000 [1.000, 1.000] | 1.000 | 0.000 | 0.000 | 2.933 |
| on_6304 | temp1 | math | 60 | 0.233 [0.150, 0.325] | 0.233 | 0.267 | 0.000 | 323.075 |
| on_6304 | temp1 | short_familiar | 30 | 0.367 [0.200, 0.550] | 0.950 | 0.317 | 0.000 | 16.133 |
| on_6304 | temp1 | short_shifted | 30 | 0.750 [0.633, 0.867] | 0.967 | 0.067 | 0.000 | 7.200 |
| on_6305 | greedy | math | 60 | 0.550 [0.417, 0.667] | 0.550 | 0.067 | 0.000 | 284.883 |
| on_6305 | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 1.000 | 0.000 | 0.000 | 7.633 |
| on_6305 | greedy | short_shifted | 30 | 0.967 [0.900, 1.000] | 1.000 | 0.000 | 0.000 | 3.300 |
| on_6305 | temp1 | math | 60 | 0.300 [0.208, 0.408] | 0.300 | 0.267 | 0.000 | 342.983 |
| on_6305 | temp1 | short_familiar | 30 | 0.350 [0.183, 0.517] | 0.967 | 0.267 | 0.000 | 15.300 |
| on_6305 | temp1 | short_shifted | 30 | 0.750 [0.633, 0.867] | 0.967 | 0.083 | 0.000 | 6.733 |
| original | greedy | math | 60 | 0.517 [0.400, 0.633] | 0.517 | 0.067 | 0.000 | 291.833 |
| original | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 0.667 | 0.333 | 0.000 | 15.500 |
| original | greedy | short_shifted | 30 | 0.967 [0.900, 1.000] | 1.000 | 0.000 | 0.000 | 3.300 |
| original | temp1 | math | 60 | 0.392 [0.292, 0.500] | 0.392 | 0.125 | 0.000 | 312.067 |
| original | temp1 | short_familiar | 30 | 0.333 [0.167, 0.500] | 0.767 | 0.467 | 0.000 | 18.633 |
| original | temp1 | short_shifted | 30 | 0.817 [0.700, 0.917] | 0.983 | 0.017 | 0.000 | 5.683 |
| teacher | greedy | math | 60 | 0.700 [0.583, 0.817] | 0.700 | 0.033 | 0.000 | 283.067 |
| teacher | greedy | short_familiar | 30 | 0.333 [0.167, 0.500] | 1.000 | 0.033 | 0.000 | 8.433 |
| teacher | greedy | short_shifted | 30 | 0.667 [0.500, 0.833] | 1.000 | 0.000 | 0.000 | 6.933 |
| teacher | temp1 | math | 60 | 0.600 [0.500, 0.700] | 0.600 | 0.067 | 0.000 | 280.025 |
| teacher | temp1 | short_familiar | 30 | 0.350 [0.183, 0.517] | 1.000 | 0.167 | 0.000 | 14.517 |
| teacher | temp1 | short_shifted | 30 | 0.667 [0.500, 0.833] | 0.950 | 0.117 | 0.000 | 9.483 |

### Matched-prompt continuations (greedy, identical prompt for every model)


**math: original correct, on-policy (6304) wrong** - `GSM8K-0006`  
Prompt: Out of the 200 Grade 5 students, 2/5 are boys and 2/3 of the girls are in the girl scout. How many girls are not in the girl scout?  
Gold: `40`

- *teacher* (correct=True, tokens=365, truncated=False): To determine how many girls are not in the Girl Scout, we need to follow these steps:  1. Calculate the number of boys in Grade 5. 2. Calculate the number of girls in Grade 5. 3. Determine how many of the girls are in the Girl Scout. 4. Subtract the number of girls in the Girl Scout from the total number of girls to find the number of girls not in the Girl Scout.  Let's start with step 1:  1. Calculate the number of 
- *original* (correct=True, tokens=318, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{Number of boys} = \frac{2}{5} \times 200 = \frac{2
- *off_6304* (correct=True, tokens=320, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{Number of boys} = \frac{2}{5} \times 200 = \frac{2
- *on_6304* (correct=False, tokens=439, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys in the Grade 5 class. 2. Calculate the number of girls in the Grade 5 class. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls to find the number of girls not in the girl scout.  Let's start with step 1:  The number of 
- *off_6305* (correct=True, tokens=340, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls to find the number of girls not in the girl scout.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{
- *on_6305* (correct=True, tokens=319, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. The total number of Grade 5 students is 200. According to the problem, 2/5 of the students are 

**math: original correct, on-policy (6304) wrong** - `GSM8K-0009`  
Prompt: Sandra, the florist around the corner, is very unhappy with Fred's incomplete order delivery. Sandra had ordered four times as many red roses as white carnations. She also ordered 200 pink calla lilies, which were five times the number of white carnations. Sandra has threatened to switch suppliers i  
Gold: `160`

- *teacher* (correct=True, tokens=243, truncated=False): To determine how many red roses Fred must deliver by 5 pm to keep Sandra's business, we need to first establish the number of white carnations Sandra ordered. Let's denote the number of white carnations as \( W \).  According to the problem, Sandra ordered 200 pink calla lilies, which were five times the number of white carnations. Therefore, we can write the equation: \[ 200 = 5W \]  To find \( W \), we divide both 
- *original* (correct=True, tokens=265, truncated=False): To determine how many red roses Fred must deliver by 5 pm, we need to follow these steps:  1. **Define Variables:**    - Let \( W \) represent the number of white carnations Fred ordered.    - Fred ordered four times as many red roses as white carnations, so the number of red roses ordered is \( 4W \).  2. **Determine the Number of Pink Calla Lilies:**    - Fred ordered 200 pink calla lilies, which were five times th
- *off_6304* (correct=False, tokens=371, truncated=False): To solve this problem, we need to determine the number of red roses Fred must deliver to satisfy Sandra's condition. Let's break it down step by step.  1. **Define Variables:**    - Let \( W \) be the number of white carnations Fred ordered.    - Fred ordered four times as many red roses as white carnations, so the number of red roses Fred ordered is \( 4W \).  2. **Determine the Number of Pink Calla Lilies:**    - F
- *on_6304* (correct=False, tokens=418, truncated=False): To solve this problem, we need to determine the number of red roses and white carnations Fred must deliver to satisfy Sandra's order requirements. Let's break it down step by step.  1. **Define Variables:**    - Let \( W \) represent the number of white carnations.    - Fred ordered four times as many red roses as white carnations, so the number of red roses is \( 4W \).  2. **Determine the Number of Pink Calla Lilie
- *off_6305* (correct=True, tokens=297, truncated=False): To solve this problem, we need to determine the number of red roses Fred must deliver to satisfy Sandra's condition. Let's break it down step by step.  1. **Define Variables:**    - Let \( W \) represent the number of white carnations.    - Fred ordered four times as many red roses as white carnations, so the number of red roses \( R \) is \( 4W \).  2. **Determine the Number of Pink Calla Lilies:**    - Fred ordered
- *on_6305* (correct=True, tokens=210, truncated=False): To determine how many red roses Fred must deliver by 5 pm, we need to follow these steps:  1. **Define Variables:**    - Let \( W \) represent the number of white carnations.    - Fred ordered 200 pink calla lilies, which are five times the number of white carnations.    - Therefore, the number of white carnations is \( \frac{200}{5} = 40 \).  2. **Determine the Number of Red Roses:**    - Fred ordered four times as 

**math: original wrong, on-policy (6304) correct** - `GSM8K-0020`  
Prompt: There are 30 students in Marissa’s class. Each student started the year with 10 pencils. After two months, 1/5 of the total pencils in class were used. At the end of the year, only 1/3 of the remaining pencils were left. How many pencils were left?  
Gold: `80`

- *teacher* (correct=False, tokens=418, truncated=False): To determine how many pencils were left in Marissa's class, we need to follow these steps:  1. Calculate the total number of pencils initially in the class. 2. Determine how many pencils were used after two months. 3. Calculate the number of pencils remaining after two months. 4. Determine how many pencils were used at the end of the year. 5. Calculate the number of pencils remaining at the end of the year.  **Step 1
- *original* (correct=False, tokens=383, truncated=False): To determine how many pencils were left in Marissa's class at the end of the year, we need to follow these steps:  1. Calculate the total number of pencils used after two months. 2. Determine the number of pencils remaining after the pencils were used. 3. Calculate the number of pencils left at the end of the year.  **Step 1: Calculate the total number of pencils used after two months.**  Initially, each of the 30 st
- *off_6304* (correct=False, tokens=380, truncated=False): To determine how many pencils were left in Marissa's class at the end of the year, we need to follow these steps:  1. Calculate the total number of pencils initially in the class. 2. Determine how many pencils were used after two months. 3. Calculate the number of pencils remaining after the use. 4. Determine how many pencils were left at the end of the year. 5. Calculate the number of pencils left at the end of the 
- *on_6304* (correct=True, tokens=352, truncated=False): To determine how many pencils were left in Marissa's class at the end of the year, we need to follow these steps:  1. Calculate the total number of pencils initially in the class. 2. Determine how many pencils were used after two months. 3. Calculate the number of pencils remaining after the use. 4. Determine how many pencils were left at the end of the year.  **Step 1: Calculate the total number of pencils initially
- *off_6305* (correct=False, tokens=320, truncated=False): To determine how many pencils were left in Marissa's class at the end of the year, we need to follow these steps:  1. Calculate the total number of pencils used after two months. 2. Determine the number of pencils remaining after the pencils were used. 3. Calculate the number of pencils left at the end of the year.  **Step 1: Calculate the total number of pencils used after two months.**  Each student started with 10
- *on_6305* (correct=True, tokens=337, truncated=False): To determine how many pencils were left in Marissa's class at the end of the year, we need to follow these steps:  1. Calculate the total number of pencils initially in the class. 2. Determine how many pencils were used after two months. 3. Calculate the number of pencils remaining after the pencils were used. 4. Determine how many pencils were left at the end of the year.  **Step 1: Calculate the total number of pen

**math: original wrong, on-policy (6304) correct** - `GSM8K-0024`  
Prompt: John makes himself a 6 egg omelet with 2 oz of cheese and an equal amount of ham.  Eggs are 75 calories each.  Cheese is 120 calories per ounce.  Ham is 40 calories per ounce.  How many calories is the omelet?  
Gold: `770`

- *teacher* (correct=True, tokens=317, truncated=False): To calculate the total number of calories in John's omelet, we need to consider the calories from each component:  1. **Eggs**: John uses 6 eggs, and each egg is 75 calories.    \[    \text{Calories from eggs} = 6 \times 75 = 450 \text{ calories}    \]  2. **Cheese**: John uses 2 ounces of cheese, and each ounce of cheese is 120 calories.    \[    \text{Calories from cheese} = 2 \times 120 = 240 \text{ calories}    \
- *original* (correct=False, tokens=290, truncated=False): To determine the total number of calories in John's omelet, we need to calculate the calories from each component of the omelet and then sum them up.  1. **Omelet Calories:**    - The omelet consists of 2 oz of cheese.    - Each ounce of cheese contains 120 calories.    - Therefore, the calories from the cheese are:      \[      2 \text{ oz} \times 120 \text{ calories/oz} = 240 \text{ calories}      \]  2. **Ham Calo
- *off_6304* (correct=False, tokens=357, truncated=False): To determine the total number of calories in John's omelet, we need to calculate the calories from each component of the omelet and then sum them up.  1. **Calculate the calories from the cheese:**    - John has 2 ounces of cheese.    - Each ounce of cheese has 120 calories.    - Therefore, the total calories from cheese is:      \[      2 \text{ ounces} \times 120 \text{ calories/ounce} = 240 \text{ calories}      \
- *on_6304* (correct=True, tokens=367, truncated=False): To determine the total number of calories in John's omelet, we need to calculate the calories contributed by each component of the omelet and then sum them up.  1. **Eggs:**    - John makes a 6 egg omelet.    - Each egg has 75 calories.    - Therefore, the total calories from eggs are:      \[      6 \text{ eggs} \times 75 \text{ calories/egg} = 450 \text{ calories}      \]  2. **Cheese:**    - John makes 2 ounces of
- *off_6305* (correct=True, tokens=272, truncated=False): To calculate the total calories in John's omelet, we need to consider the calories from the eggs, cheese, and ham.  1. **Eggs:**    - John makes a 6 egg omelet.    - Each egg has 75 calories.    - Total calories from eggs = 6 eggs * 75 calories/egg = 450 calories.  2. **Cheese:**    - John has 2 ounces of cheese.    - Each ounce of cheese has 120 calories.    - Total calories from cheese = 2 ounces * 120 calories/oun
- *on_6305* (correct=True, tokens=372, truncated=False): To determine the total number of calories in John's omelet, we need to calculate the calories from each component of the omelet and then sum them up.  1. **Omelet Calories:**    - John makes a 6-egg omelet.    - Each egg has 75 calories.    - Therefore, the total calories from the eggs are:      \[      6 \text{ eggs} \times 75 \text{ calories/egg} = 450 \text{ calories}      \]  2. **Ham Calories:**    - John makes 

**math: off-policy correct, on-policy wrong** - `GSM8K-0006`  
Prompt: Out of the 200 Grade 5 students, 2/5 are boys and 2/3 of the girls are in the girl scout. How many girls are not in the girl scout?  
Gold: `40`

- *teacher* (correct=True, tokens=365, truncated=False): To determine how many girls are not in the Girl Scout, we need to follow these steps:  1. Calculate the number of boys in Grade 5. 2. Calculate the number of girls in Grade 5. 3. Determine how many of the girls are in the Girl Scout. 4. Subtract the number of girls in the Girl Scout from the total number of girls to find the number of girls not in the Girl Scout.  Let's start with step 1:  1. Calculate the number of 
- *original* (correct=True, tokens=318, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{Number of boys} = \frac{2}{5} \times 200 = \frac{2
- *off_6304* (correct=True, tokens=320, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{Number of boys} = \frac{2}{5} \times 200 = \frac{2
- *on_6304* (correct=False, tokens=439, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys in the Grade 5 class. 2. Calculate the number of girls in the Grade 5 class. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls to find the number of girls not in the girl scout.  Let's start with step 1:  The number of 
- *off_6305* (correct=True, tokens=340, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls to find the number of girls not in the girl scout.  Let's start with the first step:  1. Calculate the number of boys:    \[    \text{
- *on_6305* (correct=True, tokens=319, truncated=False): To determine how many girls are not in the girl scout, we need to follow these steps:  1. Calculate the number of boys. 2. Calculate the number of girls. 3. Determine how many girls are in the girl scout. 4. Subtract the number of girls in the girl scout from the total number of girls.  Let's start with the first step:  1. The total number of Grade 5 students is 200. According to the problem, 2/5 of the students are 

**short-form (shifted template): original wrong, on-policy correct** - `SHORT-shifted-0026`  
Prompt: Entry country_code=FR; timestamp=2020. Extract the two-letter code only.  
Gold: `FR`

- *teacher* (correct=False, tokens=18, truncated=False): The two-letter code for France (FR) is:  ```plaintext FR ```
- *original* (correct=False, tokens=13, truncated=False): The two-letter code for the country code FR is FR.
- *off_6304* (correct=True, tokens=2, truncated=False): FR
- *on_6304* (correct=True, tokens=2, truncated=False): FR
- *off_6305* (correct=True, tokens=2, truncated=False): FR
- *on_6305* (correct=True, tokens=2, truncated=False): FR

**math: original draft hit the 512-token cap (truncated, unextractable)** - `GSM8K-0002`  
Prompt: I have 10 liters of orange drink that are two-thirds water and I wish to add it to 15 liters of pineapple drink that is three-fifths water. But as I pour it, I spill one liter of the orange drink. How much water is in the remaining 24 liters?  
Gold: `15`

- *teacher* (correct=False, tokens=512, truncated=True): To determine the amount of water in the remaining 24 liters of the mixture, we need to follow these steps:  1. **Calculate the initial amount of water in the orange drink:**    - The orange drink is two-thirds water.    - The total volume of the orange drink is 10 liters.    - Therefore, the amount of water in the orange drink is:      \[      \text{Water in orange drink} = \frac{2}{3} \times 10 = \frac{20}{3} \appro
- *original* (correct=False, tokens=512, truncated=True): To determine how much water is in the remaining 24 liters of orange drink after adding it to the 15 liters of pineapple drink, we need to follow these steps:  1. **Calculate the initial amount of water in the orange drink:**    The orange drink is two-thirds water. Therefore, the amount of water in the orange drink is:    \[    \frac{2}{3} \times 10 \text{ liters} = \frac{20}{3} \text{ liters} \approx 6.67 \text{ lit
- *off_6304* (correct=False, tokens=485, truncated=False): To solve this problem, we need to follow these steps:  1. Calculate the initial amount of water in the orange drink. 2. Determine the amount of water in the pineapple drink after adding the orange drink. 3. Calculate the total amount of water in the pineapple drink after adding the orange drink. 4. Subtract the spilled water from the total amount of water in the pineapple drink to find the remaining water.  Let's sta
- *on_6304* (correct=False, tokens=423, truncated=False): To solve this problem, we need to follow these steps:  1. Calculate the initial amount of water in the orange drink. 2. Determine the amount of water in the pineapple drink after the spill. 3. Calculate the total amount of water in the remaining 24 liters of drink.  ### Step 1: Calculate the initial amount of water in the orange drink The orange drink is two-thirds water. So, the amount of water in the orange drink i
- *off_6305* (correct=False, tokens=455, truncated=False): To solve this problem, we need to follow these steps:  1. Determine the initial amount of water in the orange drink. 2. Determine the amount of water in the pineapple drink after adding the orange drink. 3. Determine the amount of water in the orange drink after adding the pineapple drink. 4. Determine the amount of water in the remaining 24 liters of orange drink after adding the pineapple drink. 5. Determine the am
- *on_6305* (correct=False, tokens=512, truncated=True): To solve this problem, we need to follow these steps:  1. Determine the amount of water in the original 10 liters of orange drink. 2. Determine the amount of water in the 15 liters of pineapple drink. 3. Calculate the total amount of water in the original 10 liters of orange drink and the 15 liters of pineapple drink. 4. Subtract the amount of water spilled from the total amount of water. 5. Determine the amount of w


## Aligned prefix-level disagreements
# Prefix-level disagreements (bank `teacher`, seed 6304); dtv = TV(off) - TV(on)


## on-policy much closer to teacher

- `GSM8K-0036` pos 69 (math): ...' \\frac{1}{5} \\times 30 = 6 \\text{ marbles}\n   \\]\n'
  teacher top3 '  ':0.78, '3':0.22, '   \\n':0.00
  off argmax '3' (pT=0.22, TV=0.39) | on argmax '  ' (pT=0.78, TV=0.08)
- `GSM8K-0051` pos 46 (math): ...'ations first:\n\n- Each full working day includes:\n\t+ Lunch: 30 minutes\n\t+ Break: '
  teacher top3 '2':0.88, '1':0.11, '3':0.01
  off argmax '1' (pT=0.11, TV=0.64) | on argmax '2' (pT=0.88, TV=0.33)
- `SHORT-shifted-0026` pos 1 (short_shifted): ...''
  teacher top3 'The':0.48, 'To':0.23, 'FR':0.22
  off argmax 'FR' (pT=0.22, TV=0.64) | on argmax 'FR' (pT=0.22, TV=0.34)
- `GSM8K-0046` pos 126 (math): ...':\n\n1 dozen * Duration converted seconds *\n\\[ \\text{Student visits} = 10 \\times 7'
  teacher top3 ' \\':0.75, ' =':0.23, '\\':0.01
  off argmax '2' (pT=0.00, TV=0.74) | on argmax ' \\' (pT=0.75, TV=0.48)
- `GSM8K-0010` pos 53 (math): ...' \\frac{1}{3} \\times 18 = 6 \\]\nSo, the number of flamingos'
  teacher top3 ' taken':0.66, ' left':0.21, ' removed':0.04
  off argmax ' left' (pT=0.21, TV=0.57) | on argmax ' taken' (pT=0.66, TV=0.31)
- `SHORT-familiar-0001` pos 13 (short_familiar): ...'The number of crates purchased is given as "888'
  teacher top3 '".':0.52, '."':0.15, ' crates':0.14
  off argmax ' crates' (pT=0.14, TV=0.40) | on argmax '".' (pT=0.52, TV=0.16)
- `GSM8K-0054` pos 47 (math): ...'he number of times Tyrion goes out in one day.\n   - Tyrion goes out 3 times each'
  teacher top3 ' day':1.00, ' morning':0.00, ' hour':0.00
  off argmax ' day' (pT=1.00, TV=0.29) | on argmax ' day' (pT=1.00, TV=0.05)
- `SHORT-familiar-0026` pos 9 (short_familiar): ...'The destination code for this shipping label is'
  teacher top3 ' AU':0.83, ' **':0.11, ':\\n\\n':0.03
  off argmax ' AU' (pT=0.83, TV=0.28) | on argmax ' AU' (pT=0.83, TV=0.06)

## off-policy much closer to teacher

- `SHORT-shifted-0029` pos 9 (short_shifted): ...'The two-letter country code for France ('
  teacher top3 'FR':0.99, 'entry':0.01, 'country':0.00
  off argmax 'FR' (pT=0.99, TV=0.10) | on argmax 'FR' (pT=0.99, TV=0.64)
- `SHORT-shifted-0020` pos 7 (short_shifted): ...'The entry country code is DE'
  teacher top3 '.':0.81, ',':0.15, ' and':0.03
  off argmax '.' (pT=0.81, TV=0.03) | on argmax ',' (pT=0.15, TV=0.47)
- `GSM8K-0048` pos 15 (math): ...'determine how much money Suzanne has left after selling her cookies and cupcakes'
  teacher top3 ' and':0.84, ',':0.16, ' as':0.00
  off argmax ' and' (pT=0.84, TV=0.28) | on argmax ',' (pT=0.16, TV=0.58)
- `GSM8K-0027` pos 46 (math): ...'vanilla scents sold:\n   - Each vanilla scent translates into one sale.\n   - They'
  teacher top3 ' sold':0.86, ' sell':0.11, ' have':0.02
  off argmax ' sold' (pT=0.86, TV=0.12) | on argmax ' sold' (pT=0.86, TV=0.41)
- `GSM8K-0019` pos 45 (math): ...'umber of cards she keeps.\n\n1. Calculate the total number of basketball cards:\n  '
  teacher top3 ' \\':0.55, ' Miss':0.27, ' -':0.15
  off argmax ' \\' (pT=0.55, TV=0.15) | on argmax ' Miss' (pT=0.27, TV=0.42)
- `GSM8K-0054` pos 56 (math): ...'ne day.\n   - Tyrion goes out 3 times each day.\n\n2. Determine the total number of'
  teacher top3 ' times':0.68, ' face':0.21, ' mask':0.07
  off argmax ' times' (pT=0.68, TV=0.16) | on argmax ' face' (pT=0.21, TV=0.41)
- `SHORT-familiar-0016` pos 33 (short_familiar): ...'nalyze the given information:\n\n1. The invoice states that "purchased 5638 crates'
  teacher top3 ' and':0.60, '."\\n':0.36, '"':0.01
  off argmax '."\\n' (pT=0.36, TV=0.22) | on argmax '."\\n' (pT=0.36, TV=0.47)
- `GSM8K-0037` pos 53 (math): ...' each day step by step.\n\n1. **Hours Worked on Tuesday:**\n   \\[\n   \\text{Hours'
  teacher top3 ' on':0.85, ' worked':0.10, '}':0.03
  off argmax ' on' (pT=0.85, TV=0.19) | on argmax ' worked' (pT=0.10, TV=0.43)