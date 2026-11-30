#!/usr/bin/env python
"""PA4 Task 1 driver.

  python run_all.py --data-root /path/to/atml-pa4-datasets-main --out results            # everything
  python run_all.py --data-root ... --out results --stages baseline collect p2            # selected stages
  python run_all.py --data-root ... --out results_smoke --smoke                           # tiny debug run (INVALID results)
  python analyze.py --data-root ... --out results                                         # tables, CIs, figures

Stage order matters (later stages read earlier outputs):
  baseline -> collect -> p1 -> p2 -> struct24 -> probes -> p3 -> q1 -> q2 -> q3
Everything is resumable: finished conditions are skipped (use --force to redo a stage).
"""
import argparse
import sys

STAGES = ["baseline", "collect", "p1", "p2", "struct24", "probes", "p3", "q1", "q2", "q3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="atml-pa4-datasets repo root (after setup_data.py --public)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--revision", default=None, help="exact HF commit of Qwen/Qwen2.5-1.5B (use the one in data/local_source_revisions.json)")
    ap.add_argument("--smoke", action="store_true", help="tiny subsets for debugging the pipeline on a GPU")
    args = ap.parse_args()

    from pa4.runner import Runner
    rev = args.revision
    if rev is None:
        import json, pathlib
        lock = pathlib.Path(args.data_root) / "data" / "local_source_revisions.json"
        if lock.exists():
            rev = json.loads(lock.read_text())["revisions"].get("model_base")
            print("Using locked model_base revision:", rev)
    r = Runner(args.data_root, args.out, revision=rev, smoke=args.smoke)
    for st in [s for s in STAGES if s in args.stages]:
        r.log(f"##### stage {st}")
        if st == "baseline":
            r.stage_baseline(args.force)
        elif st == "collect":
            r.stage_collect(args.force)
        elif st == "p1":
            r.stage_p1(args.force)
        elif st == "p2":
            r.stage_p2(args.force)
        elif st == "struct24":
            r.stage_struct24(args.force)
        elif st == "probes":
            r.stage_probes(args.force)
        elif st == "p3":
            r.stage_p3(args.force)
        elif st == "q1":
            r.stage_q(1, args.force)
        elif st == "q2":
            r.stage_q(2, args.force)
        elif st == "q3":
            r.stage_q3(args.force)
    r.log("done")


if __name__ == "__main__":
    sys.exit(main())
