"""Run:  python -m unittest discover -s tests -v   (from the project root).

CPU/numpy tests always run.  Torch tests (quantizer, pruning, AWQ fold on a tiny random Qwen2) run when torch and
transformers are installed; they need no GPU or pretrained weights.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4 import allocation as AL
from pa4 import stats as BS
from pa4 import storage as ST
from pa4.data import hs_preprocess

try:
    import torch
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False

SHAPES = []
for _ in range(28):
    SHAPES += [(1536, 1536), (256, 1536), (256, 1536), (1536, 1536), (8960, 1536), (8960, 1536), (1536, 8960)]


class TestStorage(unittest.TestCase):
    def test_pack_roundtrip(self):
        rng = np.random.RandomState(0)
        for b in (2, 3, 4, 8):
            v = rng.randint(0, 2 ** b, size=1001).astype(np.uint8)
            p = ST.pack_bits(v, b)
            self.assertEqual(p.nbytes, math.ceil(1001 * b / 8))
            np.testing.assert_array_equal(ST.unpack_bits(p, b, 1001), v)

    def test_matrix_bytes_formula_equals_real_packing(self):
        rng = np.random.RandomState(1)
        for b in (2, 3, 4, 8):
            for d_out, d_in in [(16, 256), (7, 300), (5, 128)]:
                ng = ST.n_groups(d_in)
                codes = rng.randint(0, 2 ** b, size=(d_out, d_in)).astype(np.uint8)
                zeros = rng.randint(0, 2 ** b, size=(d_out, ng)).astype(np.uint8)
                scales = rng.rand(d_out, ng).astype(np.float16)
                p = ST.pack_matrix(codes, scales, zeros, b)
                self.assertEqual(ST.packed_nbytes(p), ST.packed_bytes_matrix(d_out, d_in, b))
                c2, s2, z2 = ST.unpack_matrix(p, b, d_out, d_in)
                np.testing.assert_array_equal(c2, codes)
                np.testing.assert_array_equal(z2, zeros)

    def test_qwen_dims(self):
        # 1536 and 8960 are multiples of 128 -> no padding; 4-bit ~ 4.28 bits/weight with b-bit zeros + fp16 scale
        self.assertAlmostEqual(ST.nominal_bits_per_weight(1536, 1536, 4), 4 + 2 * 8 / 128 * 1 + 4 / 128, places=6)

    def test_sparse_bytes(self):
        self.assertEqual(ST.sparse_bytes_matrix(80, 40), 10 + 80)


class TestAllocation(unittest.TestCase):
    def test_exact_budget_and_bounds(self):
        rng = np.random.RandomState(0)
        a = np.exp(rng.randn(len(SHAPES)))
        for target in (0.5, 0.75):
            Z = AL.zero_budget(SHAPES, target)
            for p in (1.5, 2.0, 3.0, 5.0):
                r = AL.allocate_sparsity(a, SHAPES, Z, p, 0.10, 0.85)
                self.assertEqual(int(r["z"].sum()), Z)
                n = np.array([o * i for o, i in SHAPES])
                self.assertTrue((r["s_eff"] >= 0.10 - 1e-6).all() and (r["s_eff"] <= 0.85 + 1e-6).all())
                self.assertTrue(((r["q"] * np.array([o for o, _ in SHAPES]) + r["r"]) == r["z"]).all())
                self.assertTrue((r["r"] < np.array([o for o, _ in SHAPES])).all())

    def test_more_sensitive_gets_less_sparsity(self):
        a = np.ones(len(SHAPES)); a[4] = 50.0
        Z = AL.zero_budget(SHAPES, 0.5)
        r = AL.allocate_sparsity(a, SHAPES, Z, 2.0)
        self.assertLess(r["s_eff"][4], r["s_eff"][5])

    def test_large_p_is_near_uniform(self):
        a = np.exp(np.random.RandomState(1).randn(len(SHAPES)))
        Z = AL.zero_budget(SHAPES, 0.5)
        r = AL.allocate_sparsity(a, SHAPES, Z, 60.0)
        self.assertLess(np.ptp(r["s_eff"]), 0.1)

    def test_uniform_zero_count_matches_p1_convention(self):
        self.assertEqual(AL.uniform_zero_count(1536, 1536, 0.5), 1536 * 768)

    def test_bits_budget_and_quality(self):
        rng = np.random.RandomState(0)
        bits = [2, 3, 4, 8]
        L = 40
        sizes = rng.randint(1, 20, size=L) * 1000
        nbytes = [[int(sz * (b + 0.25) / 8) for b in bits] for sz in sizes]
        sens = np.exp(rng.randn(L))
        delta = [[float(s * 2.0 ** (-2 * (b - 2) / 2)) for b in bits] for s in sens]
        budget = int(sum(nb[1] for nb in nbytes))            # "3-bit uniform" budget
        choice, used = AL.allocate_bits(delta, nbytes, budget, bits)
        self.assertLessEqual(used, budget)
        self.assertEqual(used, sum(nbytes[l][j] for l, j in enumerate(choice)))
        obj = sum(delta[l][j] for l, j in enumerate(choice))
        uni = sum(delta[l][1] for l in range(L))
        self.assertLess(obj, uni)                              # beats uniform 3-bit under the same budget
        # most sensitive units must not get fewer bits than the least sensitive ones
        order = np.argsort(-sens)
        self.assertGreaterEqual(np.mean([choice[l] for l in order[:5]]), np.mean([choice[l] for l in order[-5:]]))

    def test_infeasible_budget(self):
        with self.assertRaises(ValueError):
            AL.allocate_bits([[1, .5]], [[100, 200]], 50, [2, 3])


class TestBootstrap(unittest.TestCase):
    def test_paired_ppl_shapes_and_sign(self):
        rng = np.random.RandomState(0)
        cnt = rng.randint(50, 500, size=200)
        a = cnt * (2.0 + 0.1 * rng.randn(200))
        b = a + cnt * 0.2
        r = BS.paired_ppl(a, cnt, b, cnt, B=500)
        self.assertGreater(r["delta_ppl"], 0)
        self.assertTrue(r["excludes_zero"])
        self.assertAlmostEqual(r["delta_nll"], 0.2, places=6)

    def test_paired_hs(self):
        rng = np.random.RandomState(0)
        ll_a = rng.randn(300, 4); gold = ll_a.argmax(1)
        ll_b = ll_a.copy(); ll_b[:100] = rng.randn(100, 4)
        r = BS.paired_hs(ll_a, ll_b, gold, np.full((300, 4), 30.0), B=500)
        self.assertLess(r["acc"]["delta"], 0)


class TestHellaswagPreprocess(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(hs_preprocess(" Hello [title] world [header] foo "), "Hello. world foo")


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestTorch(unittest.TestCase):
    def test_quantizer_matches_numpy_packing(self):
        from pa4.quantization import fake_quant, verify_packing
        torch.manual_seed(0)
        for b in (2, 3, 4, 8):
            W = (torch.randn(24, 300) * 0.05).half()
            r = verify_packing(W, b)
            self.assertEqual(r["bytes_actual"], r["bytes_formula"])
            self.assertLess(r["max_abs_dequant_diff"], 2e-3)
            self.assertLessEqual(int(torch.unique(fake_quant(W[:, :128], b)[0]).numel()), 2 ** b)

    def test_quant_error_decreases_with_bits(self):
        from pa4.quantization import fake_quant
        torch.manual_seed(0)
        W = (torch.randn(64, 256) * 0.05).half()
        e = [(fake_quant(W, b).float() - W.float()).pow(2).mean().item() for b in (2, 3, 4, 8)]
        self.assertTrue(all(e[i] > e[i + 1] for i in range(3)))

    def test_prune_rows_and_24(self):
        from pa4.pruning import prune_2to4_, prune_rows_, per_row_counts
        torch.manual_seed(0)
        W = torch.randn(10, 64).half()
        sc = W.float().abs()
        W1 = W.clone(); n = prune_rows_(W1, sc, 20)
        self.assertEqual(n, 200)
        self.assertTrue(((W1 == 0).sum(1) == 20).all())
        # surviving weights are exactly the 44 largest of each row
        for r in range(10):
            kept = W[r].abs().sort(descending=True).values[:44].min()
            self.assertTrue((W1[r][W1[r] != 0].abs() >= kept - 1e-6).all())
        W2 = W.clone(); prune_2to4_(W2, sc)
        self.assertTrue(((W2.view(10, 16, 4) != 0).sum(-1) == 2).all())
        k = per_row_counts(sc, 20, 3)
        self.assertEqual(int(k.sum()), 203)
        W3 = W.clone(); prune_rows_(W3, sc, k)
        self.assertEqual(int((W3 == 0).sum()), 203)

    def test_awq_fold_preserves_function_tiny_qwen2(self):
        try:
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except Exception:
            self.skipTest("transformers missing")
        from pa4.quantization import verify_fold
        cfg = Qwen2Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=True)
        m = Qwen2ForCausalLM(cfg).eval()
        for i in range(2):
            self.assertLess(verify_fold(m, i, T=16), 1e-5)

    def test_awq_search_not_worse_than_rtn(self):
        from pa4.quantization import awq_search
        torch.manual_seed(0)
        d = 256
        X = (torch.randn(512, d) * torch.exp(torch.randn(d))).half()
        W = (torch.randn(128, d) * 0.05).half()
        res = awq_search([W], [3], X, X.abs().float().mean(0))
        base = awq_search([W], [3], X, X.abs().float().mean(0), grid=[0.0])
        self.assertLessEqual(res["err_curve"][int(np.argmin(res["err_curve"]))], base["err_curve"][0] + 1e-9)


if __name__ == "__main__":
    unittest.main()
