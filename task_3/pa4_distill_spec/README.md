# PA4 Task 3 — Policy distillation and exact speculative decoding (Qwen2.5-1.5B-Instruct ← Qwen2.5-0.5B-Instruct)

Everything needed to run the experiment on **Google Colab (T4)** is in this folder:

```
pa4_distill_spec/
├── notebooks/PA4_Task3_Colab.ipynb   ← open this in Colab (a copy is also delivered separately)
├── run_pa4.py                        ← one resumable CLI, one command per stage
├── requirements.txt
├── src/pa4/
│   ├── spec.py         exact speculative sampler (written from scratch) + target-only sampler + HF cache stepper
│   ├── toy_tests.py    Step 1: χ² validation of the sampler on exactly solvable Markov models (+ negative control)
│   ├── real_tests.py   Step 1: tokenizer/template, split-prefill, cache rollback, EOS, truncation, padding checks on Qwen
│   ├── distill.py      Steps 3–4: off-policy / on-policy forward-KL LoRA distillation, teacher pool, merging
│   ├── align.py        Step 5: prefix banks, forward/reverse KL, TV, agreement, 1−TV, PIT consistency test
│   ├── bench.py        Steps 2 & 6: counterbalanced benchmark, profile pass, step costs, cost model, break-even α
│   ├── evalqa.py       Step 7: standalone accuracy (answer-appropriate token caps)
│   ├── analysis.py     paired bootstrap tables/figures → outputs/REPORT.md
│   └── data.py, models.py, sampling.py, config.py, utils.py, prep.py
├── tests/test_sampler.py             fast CPU unit tests (python -m unittest discover -s tests -v)
└── atml-pa4-datasets-main/           the course data repository (unchanged)
```

## Running on Colab

1. Upload this whole folder to Google Drive as `MyDrive/pa4_distill_spec`.
2. Open `notebooks/PA4_Task3_Colab.ipynb` in Colab, **Runtime → Change runtime type → T4 GPU**, run the cells top to bottom.
3. Every stage writes to `pa4_distill_spec/outputs/` on Drive and is **resumable**: if Colab disconnects, re-run the same cells; finished work is detected and skipped.
4. **Do a dry run first**: set `QUICK = True` in the config cell. That uses real Qwen models but tiny budgets (writes to `outputs_quick/`) and takes ~20–30 min; it flushes out environment problems before you commit ~6 h of T4 time. A quick run is *not* a result.
5. The final report is `outputs/REPORT.md` (tables + figures in `outputs/tables`, `outputs/figures`).

Approximate T4 wall-clock for the full study: sampler tests 5 min · official prefix banks 20–40 min · baseline 25 min · off-policy training 2×~8 min · on-policy training 2×~40 min · own/spec/pure banks ~35 min · alignment ~15 min · final benchmark ~2 h · QA ~15 min. Colab free-tier sessions can disconnect; Colab Pro is more comfortable.

Stage order (`python run_pa4.py <stage>`): `data → env → prefix-banks → test-toy → test-real → baseline → train → merge → banks → align → bench → qa → analyze` (`all` runs them in order). Options: `--quick`, `--force`, `--method off|on`, `--seed N`, `--full-public`.

## What each assignment requirement maps to

| Requirement | Where |
|---|---|
| Exact sampler: draft proposal, one verification pass, accept/reject, positive residual, bonus token, cache rollback/advance | `spec.speculative_generate` |
| 100,000-sequence length-3 χ² on a 3-symbol Markov toy, correct sampler p ≥ 0.01, "residual := p" rejected at p < 0.01, joint-sequence table | `toy_tests.run_all` → `outputs/sampler_tests/` (`joint_table_*.csv`, `toy_joint_distribution.png`) |
| Variable γ, γ larger than remaining budget, one-token rounds, fully accepted rounds, EOS, truncation, history-dependent (order-2) model that exposes rollback bugs | extra toy tests + `real_tests.py` |
| Split-prefill equivalence and cache-position consistency on Qwen before timing | `real_tests.py` |
| Pretrained-draft baseline (accepted/examined, accepted/proposed, accepted prefix, target passes/token, draft passes, memory, EOS flags, paired time, warm-setup/prefill/decode, isolated step cost) | `run_pa4.py baseline`, `bench.py` |
| Off-/on-policy forward-KL LoRA, equal teacher-scored tokens (30k math + 10k short), seeds 6304/6305, all logging, cost split | `distill.py` → `outputs/distill/` |
| Common-prefix KL/rKL/TV/agreement/1−TV on teacher / original-draft / exact-spec banks and each student's own frozen rollouts, by workload/position, seed dispersion, disagreement examples | `align.py` → `outputs/alignment/` |
| Merge → fresh FP16 backbone, merged-vs-unmerged logit error, counterbalanced benchmark vs adjacent target-only, 4-part round timing, c, v_γ, Ŝ_γ, measured S_γ, break-even α, unmerged-adapter timing | `distill.merge`, `bench.py`, `analysis.py` |
| Workload / length-bin breakdown, expected vs measured acceptance, standalone accuracy with 512/32 caps, amortised break-even | `analysis.py`, `evalqa.py` |
| Paired bootstrap 95 % intervals over prompts, seeds reported separately | `analysis.py` (`paired_bootstrap` in `utils.py`) |

## Design decisions you should know about

* **Sampler**: batch size 1 per prompt, hence no padding inside the speculative sampler (padding only exists in the bulk teacher/QA sampler, which is separately tested against single-sequence decoding). The target cache always holds everything but the last emitted token; the draft cache may lag by one token after a fully accepted round and catches up on the next round. The bonus token is implemented as "residual against an all-zero q row", so rejection and full-acceptance share one code path. Proposal length is shortened near the cap (`g = min(γ, remaining−1)`) so a round never over-generates. One host sync per round.
* **Sampling law**: temperature 1, top-p 1, **no repetition penalty, no top-k** in all of my samplers (`sampling.py`, `spec.py`). Both `<|im_end|>` and `<|endoftext|>` terminate a response in every condition.
* **Loss**: full-vocabulary FP32 KL(p_T‖q_φ) from FP16 logits; adapters FP32, FP16 autocast, dynamic loss scaling, unscale → rescale by `256 / tokens-in-update` → clip(1.0) → step. An update fires once ≥ 256 scored tokens have accumulated (so a response is never split across updates); a short final update is performed. Quota is per category (30 000 math / 10 000 short); the last response is scored only up to the quota and flagged `truncated_at_quota`.
* **Schedule**: seeded permutation per (seed, category), cycled round-robin; categories interleaved by consumed-quota fraction. Off-policy: a frozen teacher pool is generated (batched, T=1, caps 192/32) along the same schedule until each quota is covered, its generation time is charged to the off-policy cost; on-policy: one fresh student rollout per presentation, batch 1, with the *current* weights.
* **Same LoRA init for both methods at a given seed** (adapter init depends only on the seed) → off/on contrasts are paired.
* **Benchmark pairing**: for every prompt an adjacent target-only run is timed; order alternates by prompt/repetition; draft order is reversed in repetition 1; γ order flips. Throughput headlines come from the non-profiled pass; the 4-phase decomposition comes from a separate synchronised pass.
* **v_γ** is measured as the cost of the (γ+1)-token verification pass (what the sampler really runs) divided by one single-token target step, at the context lengths in `Settings.cost_lengths`.
* The speedup of speculative sampling is reported against the *same-code-path* target-only sampler (not HF `generate`).

## ⚠ A data issue I found (read before interpreting prefix banks)

`scripts/setup_data.py --prefix-banks` calls `model.generate(..., temperature=1.0, top_p=1.0, top_k=0)` but does **not** override `repetition_penalty`. Both Qwen2.5-Instruct `generation_config.json` files set `repetition_penalty = 1.1`, so the provided *teacher* and *original_draft* banks are most likely **not** exact temperature-1 samples of softmax(logits), whereas my exact speculative sampler samples exactly that law. The README of the data repo says a systematic teacher-vs-speculative gap "suggests an implementation problem" — here it may instead be caused by the bank generator. To make this checkable, `align.py` additionally generates `pure_teacher` / `pure_original_draft` banks (no penalty) and runs a randomised-PIT Kolmogorov–Smirnov test of every bank against the exact target conditional (`outputs/alignment/consistency_check.json`): banks sampling the target law have uniform PIT values. Use the provided banks as the primary frozen banks (as instructed) and report the `pure_*` banks as the control if the PIT test flags the provided ones.

## Honest status of testing

I developed and tested on a CPU box with **no GPU and no access to Hugging Face**. Verified there: the sampler (full-size χ² run: primary p = 0.94 on 27 sequence categories, "residual := p" control rejected at p ≈ 0, all extra toy tests pass), every stage end-to-end on tiny random Qwen2 models with a fake tokenizer and synthetic GSM8K (`--tiny --quick`), gradient flow through LoRA, merge, resumability and the report generation. **Not verifiable here**: anything that needs the real checkpoints, CUDA or FP16 numerics (e.g. fp16 overflow behaviour, T4 timings, the real tokenizer). Hence the recommended `QUICK = True` dry run on Colab first. If something fails on the real models, the most likely places are listed in the notebook's troubleshooting cell.

`--tiny --quick` smoke test (offline, CPU): `python tests/make_smoke_data.py /tmp/repo_copy` on a *copy* of the data repo, then
`python run_pa4.py <stage> --tiny --quick --data-repo /tmp/repo_copy --out /tmp/out --ckpt /tmp/ckpt`.
