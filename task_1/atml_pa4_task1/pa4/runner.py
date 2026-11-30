"""Experiment orchestration: every compression condition is run through the same `run_condition` path
(restore pristine FP16 weights -> apply method -> identical evaluation + resource measurement -> save).

Stages (resumable; finished conditions are skipped unless --force):
  baseline  collect  p1  p2  probes  p3  struct24  q1  q2  q3
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import allocation as AL
from . import config as C
from . import storage as ST
from .calibration import INPUT_SITE, col_norm, collect, load_stats
from .data import HS_TASK_INFO, Data, hs_build
from .evaluation import HellaSwag, evaluate, greedy_continuations, mean_nll_ids
from .modeling import (Pristine, audit_model, eligible_names, environment_record, get_proj, load_model_and_tokenizer,
                       save_json, seed_all, uid)
from .pruning import (magnitude_score, per_row_counts, prune_2to4_, prune_rows_, rel_output_error, score_summary,
                      uniform_k, wanda_score)
from .quantization import quantize_model_, verify_fold, verify_packing
from .resources import benchmark, sparsity_counts
from .sensitivity import local_pruning_errors, owl_ratios, probe_pruning, probe_quant


def sname(s):
    return f"s{int(round(s * 100))}"


class Runner:
    def __init__(self, data_root, out, revision=None, smoke=False):
        self.smoke = smoke
        self.out = Path(out)
        for d in ["conditions", "raw", "calib", "sensitivity", "selection", "figures"]:
            (self.out / d).mkdir(parents=True, exist_ok=True)
        seed_all()
        self.data = Data(data_root, smoke=smoke)
        self.model, self.tok = load_model_and_tokenizer(revision)
        self.revision = revision
        self.pristine = Pristine(self.model)
        self.hs = HellaSwag(self.tok, self.data.hs)
        self.calib_ids = self.data.calib_ids()
        self.dev_ids = self.data.dev_ids()
        self.probe_ids = self.data.calib_ids(4 if smoke else C.PROBE_SEQS)
        self.units = [(i, n) for i, n, _ in eligible_names(self.model)]
        self.shapes = [tuple(get_proj(self.model, i, n).weight.shape) for i, n in self.units]
        self.uids = [uid(i, n) for i, n in self.units]
        self.audit = audit_model(self.model)
        self.n_elig = self.audit["n_eligible_weights"]
        self.n_nonelig = self.audit["n_noneligible_params"]
        # exact zeros that already exist in the pristine FP16 weights (normally 0 or a handful): the matched-budget
        # check tolerates exactly this many, because pruning an already-zero weight "costs" nothing.
        self.natural_zeros = sparsity_counts(self.model)["zeros"]
        self.act_dir = self.out / "calib" / "acts"
        self._stats = None
        # fixed qualitative continuation prompts: 3 development prefixes + 2 HellaSwag queries
        self.qual_prompts = [x[:24] for x in self.dev_ids[:3]]
        for it in self.hs.items[:2]:
            self.qual_prompts.append(self.tok(it["query"], add_special_tokens=False)["input_ids"])
        self.t_log = time.time()

    # ------------------------------------------------------------------------------------------
    def log(self, *a):
        print(f"[{time.time() - self.t_log:8.0f}s]", *a, flush=True)

    @property
    def stats(self):
        if self._stats is None:
            self._stats = load_stats(self.out / "calib")
        return self._stats

    def cond_path(self, name):
        return self.out / "conditions" / f"{name}.json"

    def done(self, name):
        return self.cond_path(name).exists()

    def load_cond(self, name):
        return json.loads(self.cond_path(name).read_text())

    # ------------------------------------------------------------------------------------------
    def storage_record(self, kind, info):
        dense = 2 * self.audit["n_total_unique_params"]
        rec = {"dense_fp16_bytes": dense, "noneligible_params": self.n_nonelig}
        if kind == "quant":
            mb = [ST.packed_bytes_matrix(do, di, info["bits"][u]) for u, (do, di) in zip(self.uids, self.shapes)]
            rec["packed_eligible_bytes"] = int(sum(mb))
            rec["packed_total_bytes"] = ST.model_bytes(self.n_nonelig, mb)
            rec["nominal_bits_per_eligible_weight"] = 8.0 * sum(mb) / self.n_elig
            rec["compression_vs_fp16"] = dense / rec["packed_total_bytes"]
            rec["bit_histogram"] = {str(b): sum(1 for u in self.uids if info["bits"][u] == b) for b in C.MIXED_BITS}
        elif kind == "pruned":
            per = info["sparsity"]["per_projection"]
            sb = [ST.sparse_bytes_matrix(per[u]["n"], per[u]["n"] - per[u]["zeros"]) for u in self.uids]
            rec["sparse_mask_plus_values_eligible_bytes"] = int(sum(sb))
            rec["sparse_total_bytes"] = ST.model_bytes(self.n_nonelig, sb)
            rec["dense_with_zeros_bytes"] = dense
            rec["compression_vs_fp16"] = dense / rec["sparse_total_bytes"]
            rec["note"] = ("sparse_* = specified model: 1 mask bit/weight + 16 bits/non-zero, byte aligned per matrix. "
                           "Dense execution of the zero-filled FP16 tensors still occupies dense_with_zeros_bytes.")
        else:
            rec["total_bytes"] = dense
        return rec

    # ------------------------------------------------------------------------------------------
    def run_condition(self, name, apply_fn, kind, force=False, extra=None):
        if self.done(name) and not force:
            self.log(f"skip {name} (done)")
            return self.load_cond(name)
        self.log(f"=== {name} ===")
        self.pristine.restore(self.model)
        torch.cuda.synchronize()
        t0 = time.time()
        info = apply_fn() or {}
        torch.cuda.synchronize()
        apply_s = time.time() - t0
        sp = sparsity_counts(self.model)
        info["sparsity"] = sp
        hs_n = len(self.hs.items) if name in C.FULL_HELLASWAG else C.HELLASWAG_DIAG
        hs_n = min(hs_n, len(self.hs.items))
        metrics, raw = evaluate(self.model, self.tok, self.data, self.hs, hs_n)
        metrics["calibration_nll_128x512"] = mean_nll_ids(self.model, self.calib_ids)
        metrics["development_nll_32x512"] = mean_nll_ids(self.model, self.dev_ids)
        self.log(f"{name}: wiki ppl {metrics['wikitext2']['ppl']:.3f}  c4 ppl {metrics['c4_val']['ppl']:.3f}  "
                 f"hs acc {metrics['hellaswag']['acc']:.4f} acc_norm {metrics['hellaswag']['acc_norm']:.4f}")
        bench = benchmark(self.model, self.calib_ids)
        cont = greedy_continuations(self.model, self.tok, self.qual_prompts)
        res = {
            "name": name, "kind": kind, "metrics": metrics, "hellaswag_examples_scored": hs_n,
            "apply_seconds": apply_s, "storage": self.storage_record(kind, info),
            "benchmark": bench, "continuations": cont,
            "achieved": {k: v for k, v in sp.items() if k != "per_projection"},
            "info": {k: v for k, v in info.items() if k != "sparsity"},
        }
        if extra:
            res["extra"] = extra
        np.savez_compressed(self.out / "raw" / f"{name}.npz", **raw)
        save_json(res, self.cond_path(name))
        # per-projection zero counts are bulky; keep them in a sidecar
        save_json(sp["per_projection"], self.out / "conditions" / f"{name}.per_projection.json")
        self.pristine.restore(self.model)
        return res

    # ======================================================================= stages ===========
    def stage_baseline(self, force=False):
        save_json(environment_record(self.model, self.revision, self.data.manifest_summary()), self.out / "environment.json")
        save_json({"audit": self.audit, "natural_zero_weights_in_pristine_model": self.natural_zeros,
                   "hellaswag_task": HS_TASK_INFO,
                   "eval_protocol": {"ppl_window": 512, "first_token_excluded": True,
                                     "wikitext2_scored_tokens": sum(w["scored_tokens"] for w in self.data.wiki),
                                     "c4_val_scored_tokens": sum(w["scored_tokens"] for w in self.data.c4val)}},
                  self.out / "protocol.json")
        # save the fixed id lists used for calibration / development / probes
        save_json({"calibration_source_rows": [r["source_row"] for r in self.data.calib],
                   "development_source_rows": [r["source_row"] for r in self.data.dev],
                   "probe_sequences": "first %d calibration sequences" % len(self.probe_ids),
                   "act_cache_token_seed": C.SEED, "act_cache_tokens": C.ACT_CACHE_TOKENS},
                  self.out / "selection" / "ids_and_seeds.json")
        self.run_condition("baseline", lambda: {}, "dense", force)

    def stage_collect(self, force=False):
        if (self.out / "calib" / "stats.pt").exists() and not force:
            self.log("skip collect (done)")
            return
        stats, meta = collect(self.model, self.calib_ids, self.out / "calib", log=self.log)
        self._stats = stats
        save_json(meta, self.out / "calib" / "collect_meta.json")

    # ---- pruning --------------------------------------------------------------------------
    def apply_prune(self, method, s=None, alloc=None, two_four=False, with_local=True):
        """method in {'mag','wanda'}; alloc: {uid: (q, r)} for nonuniform; returns info dict."""
        local = {}
        zeros_target = 0
        for i in range(len(self.model.model.layers)):
            acts = torch.load(f"{self.act_dir}/acts_block{i:02d}.pt", map_location="cuda") if with_local else None
            for name in C.PROJ_NAMES:
                lin = get_proj(self.model, i, name)
                W0 = lin.weight.data
                score = magnitude_score(W0) if method == "mag" else wanda_score(W0, col_norm(self.stats, i, name))
                W = W0.clone()
                if two_four:
                    prune_2to4_(W, score)
                elif alloc is None:
                    prune_rows_(W, score, uniform_k(W.shape[1], s))
                else:
                    q, r = alloc[uid(i, name)]
                    prune_rows_(W, score, per_row_counts(score, int(q), int(r)))
                if with_local:
                    local[uid(i, name)] = rel_output_error(W0, W, acts[INPUT_SITE[name]])
                lin.weight.copy_(W)
            del acts
        info = {"method": method, "target_sparsity": s}
        if with_local:
            v = np.array(list(local.values()))
            info["local_error"] = local
            info["local_error_mean"] = float(v.mean())
            info["local_error_median"] = float(np.median(v))
        return info

    def stage_p1(self, force=False):
        for s in C.PRUNE_SPARSITIES:
            self.run_condition(f"P1_{sname(s)}", lambda s=s: self.apply_prune("mag", s), "pruned", force)

    def save_score_distributions(self):
        p = self.out / "calib" / "score_distributions.json"
        if p.exists():
            return
        out = {}
        for i, n, m in eligible_names(self.model):
            W = m.weight.data
            out[uid(i, n)] = {"magnitude": score_summary(magnitude_score(W)),
                              "wanda": score_summary(wanda_score(W, col_norm(self.stats, i, n)))}
        save_json(out, p)

    def stage_p2(self, force=False):
        self.pristine.restore(self.model)
        self.save_score_distributions()
        for s in C.PRUNE_SPARSITIES:
            self.run_condition(f"P2_{sname(s)}", lambda s=s: self.apply_prune("wanda", s), "pruned", force)

    def stage_struct24(self, force=False):
        self.run_condition("S24_wanda_2to4", lambda: self.apply_prune("wanda", 0.5, two_four=True), "pruned", force,
                           extra={"compare_to": "P2_s50", "note": "2:4 along contiguous input channels vs per-row unstructured "
                                  "50%; quality/representation only, no sparse-tensor-core speed claim",
                                  "two_four_bits_per_group_of_4": 2 * 16 + 2 * 2,
                                  "unstructured_mask_model_bits_per_group_of_4": 4 + 2 * 16})

    # ---- sensitivity probes ---------------------------------------------------------------
    def stage_probes(self, force=False):
        d = self.out / "sensitivity"
        self.pristine.restore(self.model)
        if force or not (d / "prune_probe.json").exists():
            r = probe_pruning(self.model, self.stats, self.probe_ids, log=self.log)
            r["local"] = local_pruning_errors(self.model, self.stats, self.act_dir)
            r["owl"] = owl_ratios(self.model, self.stats)
            r["unit_order"] = self.uids
            save_json(r, d / "prune_probe.json")
            self.pristine.restore(self.model)
        if force or not (d / "quant_probe.json").exists():
            r = probe_quant(self.model, self.stats, self.act_dir, self.probe_ids, log=self.log)
            r["unit_order"] = self.uids
            save_json(r, d / "quant_probe.json")
            self.pristine.restore(self.model)

    # ---- P3 ---------------------------------------------------------------------------------
    def p3_sensitivity(self, design, target):
        P = json.loads((self.out / "sensitivity" / "prune_probe.json").read_text())
        probe_s = min(C.P3_PROBE_SPARSITIES, key=lambda x: abs(x - target))
        if design == "probe":
            a = [max(P["delta"][str(probe_s)][u], C.SENS_FLOOR) for u in self.uids]
        elif design == "local":
            a = [max(P["local"][str(probe_s)][u], 1e-8) for u in self.uids]
        elif design == "owl":
            a = [max(P["owl"][u], 1e-6) for u in self.uids]
        else:
            raise ValueError(design)
        return np.array(a)

    def p3_alloc(self, design, p, target):
        Z = AL.zero_budget(self.shapes, target)
        a = self.p3_sensitivity(design, target)
        r = AL.allocate_sparsity(a, self.shapes, Z, p, C.S_MIN, C.S_MAX)
        alloc = {u: (int(q), int(rr)) for u, q, rr in zip(self.uids, r["q"], r["r"])}
        return alloc, r, Z

    def stage_p3(self, force=False):
        sel_path = self.out / "selection" / "p3_selection.json"
        protocol = {"written_before_any_P3_test_evaluation": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "unit": "individual projection (196 units)", "bounds": [C.S_MIN, C.S_MAX],
                    "designs": C.P3_DESIGNS, "exponents": C.P3_EXPONENTS, "targets": C.P3_SPARSITIES,
                    "criterion": "lowest mean NLL on the 32x512-token C4 DEVELOPMENT manifest; test splits never consulted",
                    "ranking_rule": "per-row Wanda ranking unchanged; only per-projection zero counts vary"}
        save_json(protocol, self.out / "selection" / "p3_protocol.json")
        if force or not sel_path.exists():
            sel = {}
            for target in C.P3_SPARSITIES:
                cands = []
                self.pristine.restore(self.model)
                for design in C.P3_DESIGNS:
                    for p in C.P3_EXPONENTS:
                        alloc, r, Z = self.p3_alloc(design, p, target)
                        self.pristine.restore(self.model)
                        self.apply_prune("wanda", target, alloc=alloc, with_local=False)
                        dev = mean_nll_ids(self.model, self.dev_ids)
                        cands.append({"design": design, "p": p, "dev_nll": dev,
                                      "s_min": float(r["s_eff"].min()), "s_max": float(r["s_eff"].max())})
                        self.log(f"P3 dev {sname(target)} {design} p={p}: dev NLL {dev:.4f}")
                self.pristine.restore(self.model)
                self.apply_prune("wanda", target, with_local=False)
                uni = mean_nll_ids(self.model, self.dev_ids)
                best = min(cands, key=lambda c: c["dev_nll"])
                sel[sname(target)] = {"candidates": cands, "uniform_wanda_dev_nll": uni, "chosen": best}
            self.pristine.restore(self.model)
            save_json(sel, sel_path)
        sel = json.loads(sel_path.read_text())
        for target in C.P3_SPARSITIES:
            ch = sel[sname(target)]["chosen"]
            alloc, r, Z = self.p3_alloc(ch["design"], ch["p"], target)
            sens = self.p3_sensitivity(ch["design"], target)

            def fn(alloc=alloc, target=target, r=r, ch=ch, Z=Z, sens=sens):
                info = self.apply_prune("wanda", target, alloc=alloc)
                info.update({"chosen_design": ch["design"], "p": ch["p"], "zero_budget": int(Z),
                             "zeros_allocated": int(r["z"].sum()),
                             "sparsity_map": {u: float(x) for u, x in zip(self.uids, r["s_eff"])},
                             "sensitivity_used": {u: float(x) for u, x in zip(self.uids, sens)}})
                return info
            res = self.run_condition(f"P3_{sname(target)}", fn, "pruned", force)
            z_target = AL.zero_budget(self.shapes, target)
            assert abs(res["achieved"]["zeros"] - z_target) <= self.natural_zeros, "P3 zero count != P1/P2 budget"

    # ---- quantization ---------------------------------------------------------------------
    def apply_quant(self, bits_map, awq):
        t = quantize_model_(self.model, lambda i, n: bits_map[uid(i, n)], awq, self.act_dir, self.stats,
                            progress=self.log)
        vals = [t[u]["rel_err"] for u in self.uids]
        return {"bits": bits_map, "awq": awq, "per_projection": t, "local_error_mean": float(np.mean(vals)),
                "local_error_median": float(np.median(vals))}

    def uniform_bits(self, b):
        return {u: b for u in self.uids}

    def budget_bytes(self, b):
        return sum(ST.packed_bytes_matrix(do, di, b) for do, di in self.shapes)

    def stage_q(self, which, force=False):
        """which: 1 -> Q1 (RTN), 2 -> Q2 (AWQ-style)."""
        self.pristine.restore(self.model)
        if which == 2:
            fold = {f"block{i}": verify_fold(self.model, i) for i in (0, 13, 27)}
            save_json({"fp32_block_output_rel_diff_after_folding_random_scales": fold}, self.out / "calib" / "fold_check.json")
            self.log("fold check (rel diff, fp32):", fold)
        for b in C.QUANT_BITS:
            def fn(b=b):
                info = self.apply_quant(self.uniform_bits(b), awq=(which == 2))
                return info
            res = self.run_condition(f"Q{which}_b{b}", fn, "quant", force)
            if which == 1 and not (self.out / "calib" / f"packing_check_b{b}.json").exists():
                chk = {}
                self.pristine.restore(self.model)
                for (i, n) in [(0, "q_proj"), (13, "up_proj"), (27, "down_proj")]:
                    chk[uid(i, n)] = verify_packing(get_proj(self.model, i, n).weight.data, b)
                save_json(chk, self.out / "calib" / f"packing_check_b{b}.json")

    def q3_tables(self, design):
        P = json.loads((self.out / "sensitivity" / "quant_probe.json").read_text())
        bits = C.MIXED_BITS
        if design == "probe":
            delta = [[max(P["delta"][str(b)][u], C.SENS_FLOOR) for b in bits] for u in self.uids]
        elif design == "local":
            delta = [[P["local"][str(b)][u] for b in bits] for u in self.uids]
        else:
            raise ValueError(design)
        nbytes = [[ST.packed_bytes_matrix(do, di, b) for b in bits] for do, di in self.shapes]
        return delta, nbytes

    def q3_alloc(self, design, budget):
        delta, nbytes = self.q3_tables(design)
        choice, used = AL.allocate_bits(delta, nbytes, budget, C.MIXED_BITS)
        return {u: C.MIXED_BITS[j] for u, j in zip(self.uids, choice)}, used

    def stage_q3(self, force=False):
        sel_path = self.out / "selection" / "q3_selection.json"
        budgets = {b: self.budget_bytes(b) for b in (4, 3)}
        protocol = {"written_before_any_Q3_test_evaluation": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "unit": "individual projection (196 units)", "allowed_bits": C.MIXED_BITS,
                    "designs": C.Q3_DESIGNS, "budgets_eligible_bytes_(Q2 uniform)": budgets,
                    "criterion": "lowest mean NLL on the 32x512-token C4 DEVELOPMENT manifest; test splits never consulted",
                    "quantizer": "identical to Q2 (AWQ-style scale search + group-128 asymmetric RTN); only bits change"}
        save_json(protocol, self.out / "selection" / "q3_protocol.json")
        if force or not sel_path.exists():
            sel = {}
            for tb, budget in budgets.items():
                cands = []
                for design in C.Q3_DESIGNS:
                    bm, used = self.q3_alloc(design, budget)
                    self.pristine.restore(self.model)
                    self.apply_quant(bm, awq=True)
                    dev = mean_nll_ids(self.model, self.dev_ids)
                    hist = {str(b): sum(1 for v in bm.values() if v == b) for b in C.MIXED_BITS}
                    cands.append({"design": design, "dev_nll": dev, "bytes_used": int(used), "budget": int(budget), "hist": hist})
                    self.log(f"Q3 dev budget=INT{tb} {design}: dev NLL {dev:.4f} hist {hist}")
                sel[f"b{tb}"] = {"candidates": cands, "chosen": min(cands, key=lambda c: c["dev_nll"])}
            self.pristine.restore(self.model)
            save_json(sel, sel_path)
        sel = json.loads(sel_path.read_text())
        for tb, budget in budgets.items():
            ch = sel[f"b{tb}"]["chosen"]
            bm, used = self.q3_alloc(ch["design"], budget)

            def fn(bm=bm, ch=ch, used=used, budget=budget):
                info = self.apply_quant(bm, awq=True)
                info.update({"chosen_design": ch["design"], "budget_eligible_bytes": int(budget), "used_eligible_bytes": int(used)})
                return info
            res = self.run_condition(f"Q3_b{tb}", fn, "quant", force)
            q2 = self.load_cond(f"Q2_b{tb}") if self.done(f"Q2_b{tb}") else None
            if q2 is not None:
                assert res["storage"]["packed_total_bytes"] <= q2["storage"]["packed_total_bytes"], "Q3 exceeds Q2 budget"
