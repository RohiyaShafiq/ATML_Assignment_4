#!/usr/bin/env python
"""PA4 Task 2 runner.  Stages: check A B-train B-sweep C-eval C-bench report  (or `all`).
   PA4_QUICK=1 -> tiny budgets (smoke test only).  Every stage resumes from outputs/."""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from t2.config import get_settings, OUT

STAGES = ["check", "A", "B-train", "B-sweep", "C-eval", "C-bench", "report"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stages", nargs="*", default=["all"])
    a = ap.parse_args(); st = get_settings()
    stages = STAGES if "all" in a.stages else a.stages
    OUT.mkdir(parents=True, exist_ok=True)
    for s in stages:
        t = time.time(); print(f"\n===== stage {s} (quick={st.quick}) =====", flush=True)
        if s == "check":
            import torch; from t2.utils import env_record, save_json
            e = env_record({}); print(e); save_json(OUT / "env_check.json", e)
            from t2.mqar_data import load_eval; d = load_eval("test", 4); print("mqar ok", d["tokens"].shape)
            from t2.partC import load_cases; print("kv cases", len(load_cases(0)))
        elif s == "A":
            from t2 import partA; partA.run_all(st)
        elif s == "B-train":
            from t2 import mqar_train; mqar_train.run_train(st)
        elif s == "B-sweep":
            from t2 import mqar_train; mqar_train.run_sweep(st)
        elif s == "C-eval":
            from t2 import partC; partC.run_eval(st); partC.analyse(st)
        elif s == "C-bench":
            from t2 import partC; partC.bench_pack(st)
        elif s == "report":
            from t2 import analysis; print(analysis.build_report(st))
        else: raise SystemExit(f"unknown stage {s}")
        print(f"===== {s} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
