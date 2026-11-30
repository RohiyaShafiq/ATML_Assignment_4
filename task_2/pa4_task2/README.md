# PA4 Task 2 - Efficient Attention and Context Memory

Self-contained code for all three parts. Runs on a Colab GPU (T4 is enough; A100/L4 faster) from a Google Drive folder.

## Layout
```
run_t2.py                 CLI: stages check | A | B-train | B-sweep | C-eval | C-bench | report | all
src/t2/attn_ops.py        dense, tiled online-softmax, SDPA wrappers, dispatched-backend detection   (Part A)
src/t2/partA.py           accuracy/gradient/causality/edge cases + benchmarks                       (Part A)
src/t2/mqar_data.py       MQAR data from the course generator (train cache, frozen dev/test)        (Part B)
src/t2/mqar_model.py      2-layer d=128 models: dense, window, ELU+1 linear, local+dilated, B3      (Part B)
src/t2/mqar_train.py      training (3 seeds), B3 prediction file, forward-only T sweep              (Part B)
src/t2/kvq.py             group-64 INT4/INT2 quantisation, real bit packing, byte formulas          (Part C)
src/t2/kvcache.py         cache editing, question-aware scores, eviction/quant/hybrid, greedy decode(Part C)
src/t2/partC.py           180-prompt evaluation, paired bootstrap, pack/unpack benchmark            (Part C)
src/t2/analysis.py        tables, figures, REPORT.md;  src/t2/NOTES.md = limitations text
tests/test_core.py        unit tests (python -m pytest tests)
atml-pa4-datasets-main/   course data repo (MQAR + KV files used here)
outputs/                  all results (created on first run; resumable)
```

## Colab
Upload the whole folder to Drive (`MyDrive/pa4_task2`), open `PA4_Task2_Colab.ipynb`, choose a GPU runtime, run top to bottom. Set `QUICK=True` first for a few-minute dry run (numbers from quick mode are NOT reportable), then `QUICK=False`. Results are written to Drive, so a disconnect only costs the run in progress: re-run the same cell. Delete `outputs/` (or use a new `PA4_OUT`) before a final run after a quick run.

## Locally
```
pip install -r requirements.txt
python -m pytest tests
python run_t2.py check A B-train B-sweep C-eval C-bench report
PA4_QUICK=1 PA4_OUT=/tmp/q python run_t2.py all     # smoke test
```

## Design choices that matter (details in outputs/REPORT.md after a run)
- Part A reference is FP32 dense (tiled FP32 at L=8192, labelled). Unsupported backends/OOM are recorded, not hidden.
- Part B intervention **B3** = per layer 2 sliding-window (W=64) heads + 2 gated delta-rule heads (fixed-size state). The prediction is written to `outputs/partB/B3_prediction.json` before any test evaluation. Test is evaluated once per run, after the last update.
- Part C budget = packed INT4 token-wise bytes (codes + FP16 scale/zero per 64 values). FP16 eviction keeps the number of tokens that fit that budget; hybrid keeps ~14.8% of tokens FP16 and INT2 for the rest (same bytes, no token dropped). Quantisation is simulated; packing is real and tested to give identical values.

## Not verified
Developed and smoke-tested on CPU with tiny/toy models. The CUDA paths (fp16 kernels, SDPA backends, CUDA-event timing, profiler backend detection) and the real Qwen2.5-1.5B run were not executed here - do the QUICK dry run on Colab first. Expected cost on a T4: Part B dominates (the delta-rule heads use a Python recurrence, so `b3` runs are the slowest).
