import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# PA4 · Task 3 — Policy distillation & exact speculative decoding
**Qwen2.5-1.5B-Instruct (target/teacher) ← Qwen2.5-0.5B-Instruct (draft/student, LoRA)**

How to use
1. Upload the whole `pa4_distill_spec` folder to Google Drive (`MyDrive/pa4_distill_spec`).
2. **Runtime → Change runtime type → T4 GPU.**
3. Run the cells top to bottom. Every stage is **resumable** – after a disconnect just re-run the cells; finished stages are skipped.
4. First do a dry run with `QUICK = True` (tiny budgets, ~20–30 min, writes to `outputs_quick/`), then set `QUICK = False` for the real study (several hours on a T4).

Results end up in `outputs/REPORT.md`, `outputs/tables/`, `outputs/figures/` on your Drive.""")

code("""#@title 1 · Mount Drive and locate the project
from google.colab import drive
drive.mount('/content/drive')
import os
PROJECT = '/content/drive/MyDrive/pa4_distill_spec'   # <- change if you uploaded elsewhere
assert os.path.isdir(PROJECT), f'Folder not found: {PROJECT}'
os.chdir(PROJECT)
print(os.getcwd()); print(os.listdir('.'))""")

code("""#@title 2 · Configuration
QUICK = False        # True = smoke test with tiny budgets (NOT a result); writes to outputs_quick/
FULL_PUBLIC = False  # True = run the official `setup_data.py --public` (also streams C4/WikiText/HellaSwag; slow, not needed for Task 3)
OUT = PROJECT + ('/outputs_quick' if QUICK else '/outputs')
os.environ['PA4_OUT'] = OUT                  # all results (and merged checkpoints) go to Drive
FLAGS = ['--quick'] if QUICK else []
import subprocess, sys, time
def run(stage, *extra):
    cmd = [sys.executable, '-u', 'run_pa4.py', stage, *FLAGS, *extra]
    print('>>>', ' '.join(cmd)); t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout: print(line, end='')
    p.wait(); print(f'<<< {stage} finished in {time.time()-t0:.0f}s (exit {p.returncode})')
    if p.returncode: raise RuntimeError(f'stage {stage} failed - see output above')""")

code("""#@title 3 · GPU + dependencies
!nvidia-smi -L
!pip -q install transformers==4.57.1 huggingface_hub==0.36.2 peft==0.17.1 "datasets>=3,<5" scipy pandas matplotlib
import torch, transformers, peft
print(torch.__version__, transformers.__version__, peft.__version__, torch.cuda.is_available())""")

code("""#@title (optional) Hugging Face login - only needed if downloads are rate-limited
# from huggingface_hub import login; login()""")

md("## 4 · Data preparation")
code("""run('data', *(['--full-public'] if FULL_PUBLIC else []))   # GSM8K train/test locked files + commit-SHA lock
run('env')                                                   # environment + selected IDs record
if not QUICK:
    run('prefix-banks')   # official teacher / original-draft banks (GPU, ~20-40 min). Skipped in QUICK mode so that a
                          # tiny smoke-test bank can never block the real one (the script refuses to overwrite).""")

md("## 5 · Step 1 — validate the exact speculative sampler")
code("""run('test-toy')    # 100,000-sample chi-square on Markov toys + negative control (CPU, a few min)
run('test-real')   # tokenizer/template, split-prefill, cache rollback, EOS, truncation, padding checks on real Qwen""")

md("## 6 · Step 2 — pretrained-draft baseline")
code("run('baseline')")

md("## 7 · Steps 3-4 — off-policy and on-policy distillation (seeds 6304, 6305)\nOff-policy ≈ 8 min/seed, on-policy ≈ 40 min/seed on a T4. Re-run this cell after a disconnect; finished runs are skipped.")
code("""run('train')   # or: run('train', '--method', 'off', '--seed', '6304') to do one run at a time
run('merge')   # merge each adapter into a fresh FP16 0.5B backbone + merged/unmerged error""")

md("## 8 · Step 5 — distribution alignment on common prefixes")
code("""run('banks')   # exact-speculative bank, each student's own rollouts, pure-sampled control banks
run('align')   # forward/reverse KL, TV, agreement, 1-TV, PIT consistency test, disagreement examples""")

md("## 9 · Steps 6-7 — speculative execution, cost model, answer quality")
code("""run('bench')   # counterbalanced benchmark (original + 4 merged drafts), profile pass, fixed-64 diagnostic, step costs
run('qa')      # standalone accuracy (512-token math cap / 32-token extraction cap)""")

md("## 10 · Report")
code("""run('analyze')
from IPython.display import Markdown, display
display(Markdown(open(OUT + '/REPORT.md').read()))""")

code("""#@title Zip results for download (optional; merged checkpoints are excluded, ~1 GB each)
import zipfile, pathlib
zp = pathlib.Path(PROJECT) / 'pa4_results.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in pathlib.Path(OUT).rglob('*'):
        if f.is_file() and 'checkpoints' not in f.parts:
            z.write(f, f.relative_to(PROJECT))
print(zp, round(zp.stat().st_size/1e6, 1), 'MB')
from google.colab import files; files.download(str(zp))""")

md("""### Troubleshooting (things I could not test without a GPU)
* **CUDA OOM** in `train` / `align`: lower `bsz` in `distill.prepare_teacher_pool` (16/64) or restart the runtime and re-run the stage (it resumes).
* **NaN / many skipped updates** (`skipped_updates` in the report): FP16 overflow; check `outputs/distill/*/updates.jsonl`.
* **`prefix-banks` fails**: it needs a CUDA GPU and the GSM8K revision lock from the `data` stage.
* **A stage was interrupted halfway**: just re-run it; per-block benchmark progress is stored in `outputs/bench/blocks.jsonl`. Use `--force` only if you want to redo a finished stage.
* **Provided prefix banks vs. exact sampler**: see the README section *A data issue I found* (repetition_penalty).""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}
nbf.validate(nb)
out = Path(__file__).with_name("PA4_Task3_Colab.ipynb")
nbf.write(nb, out)
print("wrote", out)
