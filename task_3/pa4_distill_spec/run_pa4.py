#!/usr/bin/env python
"""PA4 Task 3 driver.  Every stage is resumable: finished work is detected from files under OUT/ and skipped.

    python run_pa4.py <stage> [--quick] [--tiny] [--out DIR] [--ckpt DIR] [--force]

stages (run in this order for the full study):
    data           materialise GSM8K locked files (add --full-public for the official full `--public`)
    env            record environment + selection IDs (needs `data` first)
    prefix-banks   official teacher/original-draft prefix banks (GPU)
    test-toy       chi-square validation of the exact sampler on Markov toys  (CPU, ~3 min)
    test-real      sampler / cache validation on the real Qwen models         (GPU)
    baseline       pretrained-draft speculative benchmark (stage "baseline")
    train          off- and on-policy distillation, seeds 6304 & 6305  (--method / --seed to restrict)
    merge          merge every adapter into a fresh FP16 0.5B backbone
    banks          generate exact-spec / own-student / pure-sampled prefix banks
    align          next-token alignment metrics + distribution consistency checks
    costs          isolated step costs (draft/target/verify/unmerged adapter)
    bench          final counterbalanced benchmark over original + 4 merged drafts
    qa             standalone answer quality
    analyze        tables, figures, OUT/REPORT.md
    all            everything above in order (long!)
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _early_env():
    a = sys.argv
    if "--quick" in a:
        os.environ["PA4_QUICK"] = "1"
    if "--tiny" in a:
        os.environ["PA4_TINY"] = "1"
    for flag, var in (("--out", "PA4_OUT"), ("--ckpt", "PA4_CKPT"), ("--data-repo", "PA4_DATA_REPO")):
        if flag in a:
            os.environ[var] = a[a.index(flag) + 1]


_early_env()

from pa4.config import CKPT, OUT, STUDENT_NAMES, get_settings  # noqa: E402
from pa4.utils import env_record, save_json  # noqa: E402


def stage_env(st):
    from pa4.data import Schedule, category_permutation, encode_prompt, test_prompts, train_pools
    from pa4.models import eos_ids, load_tokenizer, revisions
    import hashlib, json, random
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer("target")
    rec = env_record({"settings": st.__dict__, "eos_ids": list(eos_ids(tok)), "checkpoints_dir": str(CKPT),
                      "revisions_note": "model/dataset commit SHAs come from data/local_source_revisions.json "
                                        "(created by the first run of scripts/setup_data.py)"})
    save_json(OUT / "env.json", rec)
    prompts = test_prompts(st)
    math = [p for p in prompts if p.domain == "math"]
    diag = sorted(random.Random(f"diag:{st.ref_seed}").sample(range(len(math)), min(st.n_diag_math, len(math))))
    pools = train_pools()
    sel = {"test_prompt_ids": [p.pid for p in prompts], "fixed64_diag_prompt_ids": [math[i].pid for i in diag],
           "prompt_template_example": tok.apply_chat_template([{"role": "user", "content": "<question>"}], tokenize=False,
                                                              add_generation_prompt=True),
           "train_pool_sizes": {k: len(v) for k, v in pools.items()},
           "schedule_permutation_sha256": {f"{s}/{c}": hashlib.sha256(json.dumps(category_permutation(s, c, len(pools[c]))).encode()).hexdigest()
                                           for s in st.seeds for c in pools},
           "schedule_first20": {f"{s}/{c}": category_permutation(s, c, len(pools[c]))[:20] for s in st.seeds for c in pools},
           "seeds": st.seeds, "ref_seed": st.ref_seed}
    save_json(OUT / "selection.json", sel)
    print("env + selection saved to", OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--quick", action="store_true", help="tiny budgets for a smoke test (NOT results)")
    ap.add_argument("--tiny", action="store_true", help="tiny random models + fake tokenizer (CPU smoke test only)")
    ap.add_argument("--out"); ap.add_argument("--ckpt"); ap.add_argument("--data-repo")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--method", choices=["off", "on"]); ap.add_argument("--seed", type=int)
    ap.add_argument("--full-public", action="store_true")
    ap.add_argument("--limit-prefix-prompts", type=int)
    ap.add_argument("--no-pure-banks", action="store_true")
    args = ap.parse_args()
    st = get_settings()
    stage = args.stage
    order = ["data", "env", "prefix-banks", "test-toy", "test-real", "baseline", "train", "merge", "banks", "align",
             "costs", "bench", "qa", "analyze"]
    if stage == "all":
        for s in order:
            run_stage(s, st, args)
        return
    run_stage(stage, st, args)


def run_stage(stage, st, args):
    print(f"\n===== stage: {stage}  (quick={st.quick}) =====", flush=True)
    if stage == "env":
        stage_env(st)
    elif stage == "data":
        from pa4 import prep
        prep.prepare_public(full=args.full_public)
    elif stage == "prefix-banks":
        from pa4 import prep
        prep.prepare_prefix_banks(args.limit_prefix_prompts, args.force)
    elif stage == "test-toy":
        from pa4 import toy_tests
        toy_tests.run_all(st, OUT / "sampler_tests")
    elif stage == "test-real":
        from pa4 import real_tests
        real_tests.run(st, OUT / "sampler_tests")
    elif stage == "baseline":
        from pa4 import bench
        bench.run_benchmarks(st, "baseline", ["original"], kinds=("primary", "profile"))
        bench.measure_step_costs(st, ["original"])
    elif stage == "train":
        from pa4 import distill
        for m in ([args.method] if args.method else ["off", "on"]):
            for s in ([args.seed] if args.seed else st.seeds):
                distill.train(st, m, s, force=args.force)
    elif stage == "merge":
        from pa4 import distill
        for m in ([args.method] if args.method else ["off", "on"]):
            for s in ([args.seed] if args.seed else st.seeds):
                distill.merge(st, m, s, force=args.force)
    elif stage == "banks":
        from pa4 import align
        align.build_all_banks(st, include_pure=not args.no_pure_banks)
    elif stage == "align":
        from pa4 import align
        from pa4.models import load_tokenizer
        banks = align.collect_banks(st)
        print("banks:", {k: len(v) for k, v in banks.items()})
        df = align.compute_alignment(st, banks)
        tabs = align.summarize(df, OUT / "alignment")
        align.consistency_check(st, df, OUT / "alignment")
        align.disagreements(df, load_tokenizer("target"), OUT / "alignment", seed=st.ref_seed)
    elif stage == "costs":
        from pa4 import bench
        bench.measure_step_costs(st, bench.available_drafts(), force=args.force)
    elif stage == "bench":
        from pa4 import bench
        bench.run_benchmarks(st, "final", bench.available_drafts())
        bench.measure_step_costs(st, bench.available_drafts(), force=args.force)
    elif stage == "qa":
        from pa4 import bench, evalqa
        evalqa.run_qa(st, ["teacher"] + bench.available_drafts())
        evalqa.summarize_qa(st)
    elif stage == "analyze":
        from pa4 import analysis
        p = analysis.make_report(st)
        print("report written:", p)
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
