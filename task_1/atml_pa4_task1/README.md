# PA4 – Task 1: Pruning and post-training quantization of Qwen2.5-1.5B

**Status: written and statically reviewed, but the model/GPU parts were NOT executed in the authoring sandbox
(no torch/GPU there).** Allocation, packing/byte accounting, bootstrap and `analyze.py` were run (unit tests + synthetic
results). Do a `--smoke` run first on your GPU and `python -m unittest discover -s tests -v` (torch tests run there).

## Run (Colab T4 / any CUDA GPU)
```bash
pip install -r requirements.txt            # transformers==4.57.1, huggingface_hub==0.36.2 (+ your torch)
# in the dataset repo: python scripts/setup_data.py --public     (creates data/public_locked/*, local_source_revisions.json)
python run_all.py --data-root /path/to/atml-pa4-datasets-main --out results --smoke   # debug run, INVALID results
python run_all.py --data-root /path/to/atml-pa4-datasets-main --out results           # full, resumable
python analyze.py --data-root /path/to/atml-pa4-datasets-main --out results            # tables, CIs, figures
```
Stages: `baseline collect p1 p2 struct24 probes p3 q1 q2 q3` (`--stages ... --force`). The model revision is read
from `data/local_source_revisions.json` (`model_base`). Outputs: `results/REPORT_TABLES.md`, `results/figures/*.png`,
`results/conditions/*.json` (everything per condition), `results/raw/*.npz` (per-window NLL, per-example HellaSwag
candidate scores), `results/selection/*` (ids, seeds, selection protocols and all candidates incl. losers).

## Conditions (18) and evaluation
baseline; P1 {25,50,75}; P2 {25,50,75}; P3 {50,75}; 2:4 diagnostic; Q1/Q2 {8,4,3}; Q3 {≤INT4 bytes, ≤INT3 bytes}.
Every condition: restore pristine FP16 weights -> apply -> WikiText-2 + C4-val PPL (supplied windows, first token of each
window unscored, N and mean NLL reported) -> HellaSwag (2,000 for baseline, P1/P2/P3@50%, Q1/Q2/Q3 @INT4/INT3; first 512
otherwise; lm-eval conventions, acc and char-normalised acc_norm) -> calibration/dev NLL -> latency/memory -> fixed greedy continuations.

## Design decisions
* **Calibration stats**: one dense pass (block by block) gives Wanda column norms, mean|x| and a seeded 4096-token cache of
  dense inputs per block. Deviation from reference Wanda, which feeds *pruned* activations to later blocks.
* **P1/P2**: per-output-row pruning, `round(s·d_in)` zeros/row, excluded params never touched. Score distributions saved.
* **P3** (unit = projection, 196 units; ranking rule = Wanda per row, unchanged):
  sensitivity = isolated-removal ΔNLL (only that projection Wanda-pruned at 50% / 75%) on 16 calibration sequences;
  allocation = minimise Σ a_l s_l^p s.t. Σ n_l s_l = Z (KKT + bisection), bounds 0.10–0.85, integer repair so total zeros equal
  P1/P2 exactly. Candidates {probe, local-error, OWL} × p∈{1.5,2,3,5} are compared on the 32-seq C4 *development* manifest only;
  all are logged. Literature: OWL, Molchanov, HAWQ-V2.
* **Quantizer (Q1/Q2/Q3)**: groups of 128 input columns, asymmetric, s=(max-min)/(2^b-1) stored FP16, integer zero-point,
  round-half-even, no clipping. Packing = contiguous bit stream per matrix; scale 16 bit, zero-point b bit
  (`pa4/storage.py`, real packer tested against the byte formula; Qwen dims need no padding).
* **Q2 AWQ-style**: reproduces activation-aware per-channel scale s = mean|x|^α/√(max·min), grid α∈{0,.05..,.95}, inverse
  scale folded into RMSNorm / v_proj / up_proj (GQA-aware v→o fold), so no extra bytes. NOT reproduced: AWQ weight-clipping
  search, block-level objective, full 64k-token search, packed kernels. FP32 fold-exactness check saved in `calib/fold_check.json`.
* **Q3**: same Q2 quantizer, bits {2,3,4,8} per projection; sensitivity = isolated AWQ-quantisation ΔNLL (and a local-error
  alternative); allocation = multiple-choice knapsack (hull greedy + feasible fill) under the Q2 uniform-INT4 / INT3 *packed byte* budgets
  (total model bytes asserted ≤ Q2).
* **Resources**: sparse FP16 model = 1 mask bit/weight + 16 bit/non-zero (byte aligned per matrix) vs dense FP16; latency is measured
  dense-FP16 execution (no sparse / low-bit kernels), so measured speed-ups ≈ 1× by design; 2:4 is a quality/representation study only.

## Limitations to state in your report
Isolated probes ignore interactions between simultaneously compressed units; AWQ here is a simplified scale search;
the dense-activation Wanda variant; probe ΔNLL is floored at 1e-4 nats; results depend on one seed (6304).
Run time on a T4 is dominated by probes (~1.2k short forward passes) and per-condition evaluation; expect a few hours total.
