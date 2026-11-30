"""Fast unit tests (CPU, ~20 s):  python -m unittest discover -s tests -v   (run from the project root)"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pa4 import toy_tests as tt


class TestExactSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T, cls.D = tt.make_rows(3, 1, seed=11), tt.make_rows(3, 1, seed=23)

    def test_correct_sampler_not_rejected(self):
        r = tt.run_chain("ok", self.T, self.D, 1, [1], 3, 2, 20000, 6304)
        self.assertGreater(r["p_value"], 0.01)

    def test_wrong_residual_is_rejected(self):
        r = tt.run_chain("bad", self.T, self.D, 1, [1], 3, 2, 20000, 6304, residual="p")
        self.assertLess(r["p_value"], 0.01)

    def test_full_acceptance_when_draft_equals_target(self):
        r = tt.run_chain("self", self.T, self.T, 1, [1], 3, 2, 3000, 1)
        self.assertEqual(r["accepted_over_examined"], 1.0)

    def test_history_dependent_model_and_cache_rollback(self):      # run_chain asserts cache contents each time
        T2, D2 = tt.make_rows(3, 2, seed=31), tt.make_rows(3, 2, seed=47)
        r = tt.run_chain("o2", T2, D2, 2, [2, 1], 3, 3, 20000, 6304)
        self.assertGreater(r["p_value"], 0.01)

    def test_eos_and_cap(self):
        T3, D3 = tt.make_rows(4, 1, seed=53, eos=3), tt.make_rows(4, 1, seed=61, eos=3, p_eos=0.4)
        r = tt.run_chain("eos", T3, D3, 1, [0], 4, 4, 20000, 6304, eos=(3,))
        self.assertGreater(r["p_value"], 0.01)


if __name__ == "__main__":
    unittest.main()
